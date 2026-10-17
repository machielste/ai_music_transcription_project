const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const { test } = require('node:test');

const html = fs.readFileSync(path.join(__dirname,
  '../../src/bass_transcriber/debug_ui/fingering_highway.html'), 'utf8');
const source = html.slice(html.indexOf('    class PlaybackEngine {'),
  html.indexOf('    let comparison = null;'));

function fixture() {
  const intervals = new Set();
  const oscillators = [];
  class Media {
    constructor() {
      this.listeners = new Map();
      this.paused = true;
      this.ended = false;
      this.currentTime = 0;
      this.duration = 3600;
      this.readyState = 4;
      this.seeking = false;
    }
    addEventListener(event, callback) {
      if (!this.listeners.has(event)) this.listeners.set(event, new Set());
      this.listeners.get(event).add(callback);
    }
    removeEventListener(event, callback) { this.listeners.get(event).delete(callback); }
    emit(event) { for (const callback of this.listeners.get(event) || []) callback(); }
    load() { this.emit('loadedmetadata'); }
    async play() { this.paused = false; this.emit('playing'); }
    pause() { this.paused = true; this.emit('pause'); }
  }
  const parameter = () => ({ value: 0, setValueAtTime() {}, exponentialRampToValueAtTime() {} });
  const node = () => ({ gain: parameter(), frequency: parameter(), Q: parameter(),
    connect() {}, disconnect() { this.disconnected = true; } });
  class Context {
    constructor() { this.currentTime = 0; this.state = 'running'; }
    async resume() { this.state = 'running'; }
    createGain() { return node(); }
    createBiquadFilter() { return node(); }
    createOscillator() {
      const oscillator = Object.assign(node(), {
        start(at) { this.startAt = at; }, stop(at) { this.stopAt = at; },
      });
      oscillators.push(oscillator);
      return oscillator;
    }
  }
  const sandbox = { Audio: Media, window: { AudioContext: Context },
    document: {body: {appendChild() {}}},
    dom: { trackVolume: {value: '0.7'}, midiVolume: {value: '0.75'} },
    updatePlaybackButton() {},
    setInterval(callback) { intervals.add(callback); return callback; },
    clearInterval(callback) { intervals.delete(callback); },
  };
  vm.createContext(sandbox);
  vm.runInContext(source + '\nglobalThis.Engine = PlaybackEngine;', sandbox);
  const notes = Array.from({length: 12204}, (_, i) => ({
    pitch: 38, start_seconds: i * .25, end_seconds: i * .25 + .2,
  }));
  return { engine: new sandbox.Engine(notes), intervals, oscillators };
}

test('album playback streams without whole-file decoding and bounds scheduled notes', async () => {
  const {engine, intervals, oscillators} = fixture();
  await engine.load();
  assert.equal(engine.media.src, '/audio');
  assert.equal(engine.media.preload, 'metadata');
  assert.equal(engine.duration, 3600);
  await engine.play();
  assert.equal(intervals.size, 1);
  assert.equal(oscillators.length, 2);
  assert.equal(engine.voices.size, 2);
  const voice = [...engine.voices][0];
  voice.oscillator.onended();
  assert.equal(engine.voices.size, 1);
  assert.ok(voice.envelope.disconnected);
  assert.ok(voice.oscillator.disconnected);
  engine.pause();
  assert.equal(engine.voices.size, 0);
  assert.equal(intervals.size, 0);
});

test('late seeks and repeated seek events do not accumulate nodes or timers', async () => {
  const {engine, intervals, oscillators} = fixture();
  await engine.load();
  await engine.play();
  for (const position of [1800, 5, 3000, 1800]) {
    await engine.seek(position);
    assert.equal(engine.position, position);
    assert.equal(engine.voices.size, 0);
    engine.media.emit('seeked');
    engine.media.emit('playing');
    assert.ok(engine.voices.size <= 2);
    assert.equal(intervals.size, 1);
  }
  assert.ok(oscillators.length < 25);
  engine.pause();
  await engine.seek(42);
  assert.equal(engine.playing, false);
  assert.equal(intervals.size, 0);
});

test('buffering freezes the shared clock and cancels MIDI until media resumes', async () => {
  const {engine, intervals} = fixture();
  await engine.load();
  await engine.play();
  engine.media.currentTime = 5;
  engine.media.readyState = 2;
  engine.media.emit('waiting');
  engine.context.currentTime = 100;
  assert.equal(engine.position, 5);
  assert.equal(engine.voices.size, 0);
  assert.equal(intervals.size, 0);
  engine.media.readyState = 4;
  engine.media.emit('playing');
  assert.equal(engine.voices.size, 2);
  engine.setMidiVolume(0);
  assert.equal(engine.voices.size, 0);
  engine.setMidiVolume(.75);
  assert.equal(engine.voices.size, 2);
  engine.media.ended = true;
  engine.media.emit('ended');
  assert.equal(engine.playing, false);
  assert.equal(intervals.size, 0);
});

test('a pause during asynchronous resume prevents playback from restarting', async () => {
  const {engine, intervals} = fixture();
  await engine.load();
  let resume;
  engine.context.resume = () => new Promise(resolve => {resume = resolve;});
  const playing = engine.play();
  engine.pause();
  resume();
  await playing;
  assert.equal(engine.media.paused, true);
  assert.equal(intervals.size, 0);
});

test('voices remain bounded through an entire album rather than accumulating', async () => {
  const {engine, intervals} = fixture();
  await engine.load();
  await engine.play();
  let maximumVoices = 0;
  for (let time = 0; time <= 3440; time += .1) {
    engine.media.currentTime = time;
    engine.context.currentTime = time;
    for (const voice of [...engine.voices]) {
      if (voice.oscillator.stopAt <= time) voice.oscillator.onended();
    }
    for (const tick of intervals) tick();
    maximumVoices = Math.max(maximumVoices, engine.voices.size);
  }
  assert.ok(maximumVoices <= 3);
  assert.equal(engine.voices.size, 0);
  assert.equal(engine.nextNoteIndex, 12204);
});
