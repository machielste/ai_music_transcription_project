// Runs listen.js as Codex code mode would, without Codex: tools.exec_command runs the real
// command in Windows PowerShell in the job folder, and audio(), text(), store() and load() are
// stand-ins that record what the helper hands over. Faults imitate what Codex or the shell can
// return. Usage: node listen_harness.cjs <listen.js> <folder> <calls.json>; prints JSON.
'use strict';
const fs = require('fs');
const {spawnSync} = require('child_process');

const [source, folder, callsFile] = process.argv.slice(2);
// {"number": "NaN"} stands for a number that JSON cannot carry.
const calls = JSON.parse(fs.readFileSync(callsFile, 'utf8'),
  (key, value) => (value && typeof value === 'object' && 'number' in value ? Number(value.number) : value));
let items = [];
let fault = null;
const commands = [];
const stored = new Map();

function run(cmd) {
  commands.push(cmd);
  const done = spawnSync('powershell.exe', ['-NoProfile', '-NonInteractive', '-Command', cmd],
                         {cwd: folder, encoding: 'latin1', maxBuffer: 1 << 28, windowsHide: true});
  return {output: (done.stdout || '') + (done.stderr || ''), exit_code: done.status,
          wall_time_seconds: 0.1};
}

let pending = null;
globalThis.tools = {
  async exec_command(args) {
    let result = run(args.cmd);
    if (fault === 'truncate' && result.output.length > 2000) {  // Codex keeps head and tail.
      const keep = 1000;
      result.output = result.output.slice(0, keep) + '\n...1234 tokens truncated...\n' +
                      result.output.slice(-keep);
    } else if (fault === 'launcher') {
      result = {output: 'error: uv trampoline failed to spawn Python child process\n' +
                        '  Caused by: permission denied (os error 5)\n', exit_code: 0};
    } else if (fault === 'exit') {
      result.exit_code = 1;
    } else if (fault === 'notwav' && /^LISTEN-BYTES 0 /m.test(result.output)) {
      const lines = result.output.split(/\r?\n/);
      const at = lines.findIndex((line) => line.startsWith('LISTEN-BYTES 0 '));
      const size = Buffer.from(lines[at + 1], 'base64').length;
      const junk = Buffer.alloc(size, 'Python error text, not sound. ');
      lines[at + 1] = junk.toString('base64');
      result.output = lines.join('\n');
    } else if (fault === 'pending' && !args.cmd.startsWith('Remove-Item')) {
      pending = result;
      return {output: '', session_id: 7, wall_time_seconds: 30};
    }
    return result;
  },
  async write_stdin(args) {
    const result = pending;
    pending = null;
    return result || {output: '', session_id: args.session_id};
  },
};
globalThis.text = (value) => items.push({type: 'text', text: String(value)});
globalThis.audio = (item) => items.push({type: 'audio', mimeType: item.mimeType, data: item.data});
globalThis.store = (key, value) => stored.set(key, value);
globalThis.load = (key) => stored.get(key);

(async () => {
  store('listen', fs.readFileSync(source, 'latin1'));
  const results = [];
  for (const call of calls) {
    const listen = eval(load('listen'));  // As in a later exec call.
    items = [];
    fault = call.fault || null;
    const before = commands.length;
    try {
      const result = call.code === undefined ? await listen(...call.args)
        : await new (async () => {}).constructor(call.code)();  // A whole exec call.
      results.push({ok: true, result, items, commands: commands.length - before});
    } catch (error) {
      results.push({ok: false, error: String(error.message || error), items,
                    commands: commands.length - before});
    }
  }
  process.stdout.write(JSON.stringify({results, commands}));
})();
