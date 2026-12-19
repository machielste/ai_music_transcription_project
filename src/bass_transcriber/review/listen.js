// listen.js: hear excerpts of mix.flac or bass.wav through the Codex code tool's audio().
// Optional; staged in each Astra job folder. Evaluating this file returns the listen function.
//
//   store('listen', (await tools.exec_command({cmd: 'Get-Content -Raw listen.js',
//                                              login: false, max_output_tokens: 40000})).output);
//   const listen = eval(load('listen'));      // again in each later exec call
//   await listen('bass', 92.5, 6);            // bass.wav from 1:32.5 for 6 s, normal speed
//   await listen('mix', '1:32.5', 6, {speed: 0.5, pitch: 'keep'});
//
// listen(source, start, duration, options) cuts `duration` seconds of the recording from
// `start` (seconds or "m:ss.s") with FFmpeg in a PowerShell command, checks the result and
// only then calls audio(). Each part is preceded by a text label with the source, recording
// time, clip length, speed, pitch and gain. Options: speed (0.25-2, default 1), pitch ('keep':
// time-stretched, pitch unchanged; 'tape': pitch moves with speed), gainDb (-24..24, default 0).
// Sound is mono 24 kHz 16-bit PCM WAV. The level is unchanged unless asked, except that a peak
// that would clip lowers the whole call by one fixed gain, which keeps its dynamics; the label
// says so. A silent excerpt is reported as text and not sent. Errors are thrown before any
// audio() call. FFmpeg's messages are only ever quoted as text.
(() => {
  'use strict';
  const FILES = {mix: 'mix.flac', bass: 'bass.wav'};
  const RATE = 24000;          // Hz of the WAV handed to audio()
  const MAX_SECONDS = 30;      // the most sound one call returns, after any speed change
  const PART_SECONDS = 12;     // the longest single audio() item
  const READ_BYTES = 600000;   // per command: 800,000 base64 characters, under Codex's 1 MiB cap
  const CEILING = 0.966;       // -0.3 dBFS
  const SILENT = 1e-4;         // -80 dBFS
  const DIR = 'work\\listen';
  const LOG = 'work\\listen-log.jsonl';
  const KEYS = ['speed', 'pitch', 'gainDb'];
  const B64 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/';
  const INDEX = new Int16Array(128).fill(-1);
  for (let i = 0; i < 64; i++) INDEX[B64.charCodeAt(i)] = i;

  const quote = (text) => "'" + String(text).replace(/'/g, "''") + "'";
  const fixed = (value) => value.toFixed(6);
  const clock = (seconds) => {
    const ms = Math.round(seconds * 1000);
    const minutes = Math.floor(ms / 60000);
    return minutes + ':' + ((ms - minutes * 60000) / 1000).toFixed(3).padStart(6, '0');
  };
  const decibels = (gain) => 20 * Math.log10(gain);
  const signed = (value) => (value > 0 ? '+' : '') + value.toFixed(1);

  function encode(bytes) {
    const parts = [];
    for (let i = 0; i < bytes.length; i += 49152) {
      const end = Math.min(i + 49152, bytes.length);
      let chunk = '';
      for (let j = i; j < end; j += 3) {
        const n = (bytes[j] << 16) | ((j + 1 < end ? bytes[j + 1] : 0) << 8) |
                  (j + 2 < end ? bytes[j + 2] : 0);
        chunk += B64[n >> 18] + B64[(n >> 12) & 63] +
                 (j + 1 < end ? B64[(n >> 6) & 63] : '=') + (j + 2 < end ? B64[n & 63] : '=');
      }
      parts.push(chunk);
    }
    return parts.join('');
  }

  function decode(text) {
    if (text.length % 4 || !/^[A-Za-z0-9+/]*={0,2}$/.test(text)) return null;
    const pad = text.endsWith('==') ? 2 : text.endsWith('=') ? 1 : 0;
    const bytes = new Uint8Array(text.length / 4 * 3 - pad);
    let k = 0;
    for (let i = 0; i < text.length; i += 4) {
      const n = (INDEX[text.charCodeAt(i)] << 18) | (INDEX[text.charCodeAt(i + 1)] << 12) |
                ((INDEX[text.charCodeAt(i + 2)] & 63) << 6) | (INDEX[text.charCodeAt(i + 3)] & 63);
      bytes[k++] = n >> 16;
      if (k < bytes.length) bytes[k++] = (n >> 8) & 255;
      if (k < bytes.length) bytes[k++] = n & 255;
    }
    return bytes;
  }

  function ascii(text) {
    const bytes = new Uint8Array(text.length);
    for (let i = 0; i < text.length; i++) bytes[i] = text.charCodeAt(i) & 127;
    return bytes;
  }

  function seconds(value, name) {
    if (typeof value === 'string') {
      const match = /^\s*(?:(\d+):)?(\d+(?:\.\d+)?)\s*$/.exec(value);
      if (match) value = (match[1] ? Number(match[1]) * 60 : 0) + Number(match[2]);
    }
    if (typeof value !== 'number' || !Number.isFinite(value)) {
      throw new Error(`listen: ${name} must be seconds or "m:ss.s", not ${JSON.stringify(value)}`);
    }
    return value;
  }

  // What the shell printed besides the data: FFmpeg's and PowerShell's messages, as text.
  function noise(output) {
    const lines = output.split(/\r?\n/).filter((line) => line && !/^[A-Za-z0-9+/=]{200,}$/.test(line));
    const text = lines.join(' | ').replace(/\s+/g, ' ').trim();
    return text.length > 300 ? text.slice(0, 300) + '...' : text;
  }

  async function shell(cmd) {
    let result = await tools.exec_command(
      {cmd, login: false, max_output_tokens: 400000, yield_time_ms: 30000});
    if (typeof result === 'string') return {output: result, code: undefined};
    let output = String(result.output ?? '');
    for (let polls = 0; result.exit_code === undefined && result.session_id !== undefined; polls++) {
      if (polls >= 8) throw new Error('listen: the command did not finish');
      result = await tools.write_stdin(
        {session_id: result.session_id, chars: '', yield_time_ms: 30000, max_output_tokens: 400000});
      output += String(result.output ?? '');
    }
    return {output, code: result.exit_code};
  }

  function readCommand(out, offset) {
    return `$o=${quote(out)}; $p=(Resolve-Path -LiteralPath $o).ProviderPath; ` +
      `$f=[IO.File]::OpenRead($p); try { $L=$f.Length; $m=[Math]::Max(0,[Math]::Min(${READ_BYTES},$L-${offset})); ` +
      `[void]$f.Seek(${offset},[IO.SeekOrigin]::Begin); $b=[byte[]]::new($m); $n=0; ` +
      `while ($n -lt $m) { $r=$f.Read($b,$n,$m-$n); if ($r -le 0) { break }; $n+=$r }; ` +
      `"LISTEN-BYTES ${offset} $n $L"; [Convert]::ToBase64String($b,0,$n); 'LISTEN-END' } ` +
      `finally { $f.Close() }`;
  }

  // One piece of the rendered file, or an error that quotes what the shell said.
  async function take(cmd, offset, file) {
    const {output, code} = await shell(cmd);
    if (/^LISTEN-MISSING/m.test(output)) {
      throw new Error(`listen: ${file} is not in this folder` +
                      (file === FILES.bass ? '; no bass stem was kept for this song' : ''));
    }
    const failed = /^LISTEN-FAILED (.*)$/m.exec(output);
    if (failed) throw new Error(`listen: FFmpeg could not cut ${file} (exit ${failed[1].trim()}): ${noise(output)}`);
    const lines = output.split(/\r?\n/);
    const at = lines.findIndex((line) => line.startsWith('LISTEN-BYTES '));
    const head = at < 0 ? null : /^LISTEN-BYTES (\d+) (\d+) (\d+)\s*$/.exec(lines[at]);
    if (!head || lines[at + 2] === undefined || lines[at + 2].trim() !== 'LISTEN-END' ||
        Number(head[1]) !== offset || (code !== undefined && code !== 0)) {
      throw new Error(`listen: incomplete or truncated output (exit ${code}): ${noise(output)}`);
    }
    const bytes = decode(lines[at + 1].trim());
    if (!bytes || bytes.length !== Number(head[2])) {
      throw new Error('listen: the audio data arrived damaged or truncated');
    }
    return {bytes, total: Number(head[3])};
  }

  // Float samples of a complete mono 24 kHz IEEE-float WAV file, or an error.
  function samples(bytes) {
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const tag = (at) => String.fromCharCode(bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]);
    if (bytes.length < 44 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE' ||
        view.getUint32(4, true) !== bytes.length - 8) {
      throw new Error('listen: FFmpeg did not produce a complete WAV file');
    }
    let format = null;
    for (let at = 12; at + 8 <= bytes.length;) {
      const size = view.getUint32(at + 4, true);
      const body = at + 8;
      if (body + size > bytes.length) break;
      if (tag(at) === 'fmt ' && size >= 16) {
        let kind = view.getUint16(body, true);
        if (kind === 0xFFFE && size >= 26) kind = view.getUint16(body + 24, true);
        format = {kind, channels: view.getUint16(body + 2, true), rate: view.getUint32(body + 4, true),
                  bits: view.getUint16(body + 14, true)};
      } else if (tag(at) === 'data') {
        if (!format || format.kind !== 3 || format.channels !== 1 || format.rate !== RATE ||
            format.bits !== 32 || size % 4) {
          throw new Error('listen: FFmpeg produced an unexpected WAV format');
        }
        const values = new Float32Array(size / 4);
        for (let i = 0; i < values.length; i++) {
          values[i] = view.getFloat32(body + 4 * i, true);
          if (!Number.isFinite(values[i])) throw new Error('listen: the excerpt contains invalid samples');
        }
        return values;
      }
      at = body + size + (size & 1);
    }
    throw new Error('listen: FFmpeg did not produce a complete WAV file');
  }

  function wav(values, gain) {
    const bytes = new Uint8Array(44 + 2 * values.length);
    const view = new DataView(bytes.buffer);
    const put = (at, text) => { for (let i = 0; i < 4; i++) bytes[at + i] = text.charCodeAt(i); };
    put(0, 'RIFF'); view.setUint32(4, 36 + 2 * values.length, true); put(8, 'WAVE');
    put(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true);
    view.setUint16(22, 1, true); view.setUint32(24, RATE, true); view.setUint32(28, 2 * RATE, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true);
    put(36, 'data'); view.setUint32(40, 2 * values.length, true);
    for (let i = 0; i < values.length; i++) {
      const value = Math.round(values[i] * gain * 32767);
      view.setInt16(44 + 2 * i, Math.max(-32768, Math.min(32767, value)), true);
    }
    return bytes;
  }

  function checked(source, start, duration, options) {
    const file = FILES[source];
    if (!file) throw new Error(`listen: source must be 'mix' or 'bass', not ${JSON.stringify(source)}`);
    if (options === null || typeof options !== 'object' || Array.isArray(options)) {
      throw new Error('listen: options must be an object such as {speed: 0.5}');
    }
    const unknown = Object.keys(options).filter((key) => !KEYS.includes(key));
    if (unknown.length) throw new Error(`listen: unknown option ${unknown.join(', ')}; use ${KEYS.join(', ')}`);
    start = seconds(start, 'start');
    duration = seconds(duration, 'duration');
    const speed = options.speed === undefined ? 1 : options.speed;
    const pitch = options.pitch === undefined ? 'keep' : options.pitch;
    const gainDb = options.gainDb === undefined ? 0 : options.gainDb;
    if (start < 0) throw new Error('listen: start must not be negative');
    if (duration < 0.1) throw new Error('listen: duration must be at least 0.1 seconds');
    if (typeof speed !== 'number' || !Number.isFinite(speed) || speed < 0.25 || speed > 2) {
      throw new Error('listen: speed must be a number from 0.25 to 2');
    }
    if (pitch !== 'keep' && pitch !== 'tape') throw new Error("listen: pitch must be 'keep' or 'tape'");
    if (typeof gainDb !== 'number' || !Number.isFinite(gainDb) || Math.abs(gainDb) > 24) {
      throw new Error('listen: gainDb must be a number from -24 to 24');
    }
    let filter = 'anull';
    let rate = speed;
    if (speed !== 1 && pitch === 'tape') {
      const shifted = Math.round(48000 * speed);
      rate = shifted / 48000;
      filter = `aresample=48000,asetrate=${shifted}`;
    } else if (speed !== 1) {
      filter = speed < 0.5 ? `atempo=0.5,atempo=${(speed / 0.5).toFixed(6)}` : `atempo=${speed.toFixed(6)}`;
    }
    if (duration / rate > MAX_SECONDS + 1e-9) {
      throw new Error(`listen: ${duration} s at speed ${speed} lasts ${(duration / rate).toFixed(1)} s; ` +
                      `one call returns at most ${MAX_SECONDS} s, so split it`);
    }
    return {source, file, start, duration, speed: rate, pitch, gainDb, filter};
  }

  async function log(entry, out) {
    const json = JSON.stringify(entry).replace(/[^ -~]/g,
      (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
    try {
      await shell(`Remove-Item -LiteralPath ${quote(out)} -Force -ErrorAction SilentlyContinue; ` +
                  `New-Item -ItemType Directory -Force -Path 'work' | Out-Null; ` +
                  `Add-Content -LiteralPath ${quote(LOG)} -Encoding UTF8 -Value ` +
                  `([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('${encode(ascii(json))}')))`);
    } catch (error) { /* The log is a convenience; listening does not depend on it. */ }
  }

  return async function listen(source, start, duration, options = {}) {
    const entry = {at: new Date().toISOString(), source, start, duration, options, status: 'failed'};
    const id = Date.now().toString(36) + Math.random().toString(36).slice(2, 8);
    const out = `${DIR}\\clip-${id}.wav`;
    try {
      const r = checked(source, start, duration, options);
      Object.assign(entry, {start: r.start, duration: r.duration});
      const render = [
        "$ProgressPreference='SilentlyContinue'",
        `$s=${quote(r.file)}; $d=${quote(DIR)}; $o=${quote(out)}`,
        "if (-not (Test-Path -LiteralPath $s -PathType Leaf)) { 'LISTEN-MISSING'; exit 3 }",
        'New-Item -ItemType Directory -Force -Path $d | Out-Null',
        "Get-ChildItem -LiteralPath $d -Filter '*.wav' | Where-Object { $_.LastWriteTime -lt (Get-Date).AddMinutes(-30) } | Remove-Item -Force -ErrorAction SilentlyContinue",
        `& ffmpeg -nostdin -hide_banner -loglevel error -y -ss ${fixed(r.start)} -t ${fixed(r.duration)} ` +
          `-i $s -map 0:a:0 -af ${quote(r.filter)} -ac 1 -ar ${RATE} -c:a pcm_f32le ` +
          '-map_metadata -1 -fflags +bitexact -flags:a +bitexact -f wav $o',
        '$c=$LASTEXITCODE',
        'if ($c -ne 0 -or -not (Test-Path -LiteralPath $o -PathType Leaf)) { ' +
          'Remove-Item -LiteralPath $o -Force -ErrorAction SilentlyContinue; "LISTEN-FAILED $c"; exit 4 }',
        readCommand(out, 0),
      ].join('; ');
      let {bytes, total} = await take(render, 0, r.file);
      const pieces = [bytes];
      for (let offset = bytes.length; offset < total;) {
        const piece = await take(readCommand(out, offset), offset, r.file);
        if (piece.total !== total || !piece.bytes.length) throw new Error('listen: the excerpt changed while it was read');
        pieces.push(piece.bytes);
        offset += piece.bytes.length;
      }
      bytes = new Uint8Array(total);
      let at = 0;
      for (const piece of pieces) { bytes.set(piece, at); at += piece.length; }
      const values = samples(bytes);
      const expected = Math.round(r.duration / r.speed * RATE);
      const slack = Math.round(0.05 * RATE);
      if (!values.length) {
        throw new Error(`listen: there is no sound in ${r.file} at ${clock(r.start)}; it starts after the end of the recording`);
      }
      if (values.length > expected + slack) throw new Error('listen: the excerpt is longer than requested');
      const ended = values.length < expected - slack;
      // Time-stretching may come out a few milliseconds short; only a real end is reported.
      const heard = ended ? values.length / RATE * r.speed : r.duration;
      let peak = 0;
      for (const value of values) peak = Math.max(peak, Math.abs(value));
      const base = {source: r.source, file: r.file, start: r.start, end: r.start + heard,
                    requestedSeconds: r.duration, speed: r.speed, pitch: r.speed === 1 ? 'unchanged' : r.pitch,
                    endedEarly: ended};
      if (peak < SILENT) {
        Object.assign(entry, {status: 'silent', clip_seconds: 0});
        const note = `${r.file} ${clock(r.start)}-${clock(r.start + heard)} is silent (below -80 dBFS); nothing was sent.`;
        text(note);
        return {...base, silent: true, clipSeconds: 0, parts: 0, labels: [note]};
      }
      const asked = Math.pow(10, r.gainDb / 20);
      const gain = peak * asked > CEILING ? CEILING / peak : asked;
      const count = Math.ceil(values.length / (PART_SECONDS * RATE));
      const size = Math.ceil(values.length / count);
      let speedText = 'normal speed';
      if (r.speed !== 1) {
        speedText = `speed ${r.speed.toFixed(3).replace(/0+$/, '').replace(/\.$/, '')}x, ` + (r.pitch === 'tape'
          ? `pitch ${Math.abs(12 * Math.log2(r.speed)).toFixed(1)} semitones ${r.speed < 1 ? 'lower' : 'higher'} (tape)`
          : 'pitch kept (time-stretched)');
      }
      let gainText = `gain ${signed(decibels(gain))} dB`;
      if (gain < asked) gainText += ` (${signed(r.gainDb)} dB asked, lowered so that peaks do not clip)`;
      gainText += `, peak ${signed(decibels(peak * gain))} dBFS`;
      const parts = [];
      for (let i = 0; i < count; i++) {
        const from = i * size;
        const part = values.subarray(from, Math.min(values.length, from + size));
        const begin = r.start + from / RATE * r.speed;
        const label = `${count > 1 ? `[part ${i + 1}/${count}] ` : ''}${r.file} ${clock(begin)}-` +
          `${clock(i === count - 1 ? r.start + heard : begin + part.length / RATE * r.speed)} of the recording` +
          ` | clip ${(part.length / RATE).toFixed(3)} s | ${speedText} | ${gainText}` +
          ' | converted to mono 24 kHz 16-bit' + (ended && i === count - 1 ? ' | the recording ends here' : '');
        parts.push({label, data: encode(wav(part, gain))});
      }
      for (const part of parts) {
        text(part.label);
        audio({type: 'audio', mimeType: 'audio/wav', data: part.data});
      }
      const clipSeconds = values.length / RATE;
      Object.assign(entry, {status: 'handed_to_audio', clip_seconds: Number(clipSeconds.toFixed(3)),
                            parts: count, gain_db: Number(decibels(gain).toFixed(2))});
      return {...base, silent: false, clipSeconds, parts: count, gainDb: decibels(gain),
              peakDb: decibels(peak * gain), labels: parts.map((part) => part.label)};
    } catch (error) {
      entry.error = String(error && error.message || error).slice(0, 300);
      throw error;
    } finally {
      await log(entry, out);
    }
  };
})()
