"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync(
  require("node:path").join(__dirname, "../src/unpack/engines/frida_seccomp_guard.js"),
  "utf8",
);

function runForArch(arch) {
  const allocations = [];
  const messages = [];

  function memoryView(buffer, offset = 0) {
    return {
      add(amount) {
        return memoryView(buffer, offset + amount);
      },
      writeByteArray(value) {
        Buffer.from(value).copy(buffer, offset);
      },
      writeU8(value) {
        buffer.writeUInt8(value, offset);
      },
      writeU16(value) {
        buffer.writeUInt16LE(value, offset);
      },
      writeU32(value) {
        buffer.writeUInt32LE(value >>> 0, offset);
      },
      writePointer() {},
      readU16() {
        return buffer.readUInt16LE(offset);
      },
      readU32() {
        return buffer.readUInt32LE(offset);
      },
    };
  }

  const context = {
    Process: {
      arch,
      id: 321,
      pointerSize: arch === "arm" ? 4 : 8,
      getModuleByName() {
        return {
          getExportByName(name) {
            return name;
          },
        };
      },
      enumerateThreads() {
        return [{ id: 321 }];
      },
    },
    Memory: {
      alloc(size) {
        const buffer = Buffer.alloc(size);
        allocations.push(buffer);
        return memoryView(buffer);
      },
    },
    NativeFunction: function NativeFunction(name) {
      if (name === "prctl" || name === "syscall") return () => 0;
      if (name === "gettid") return () => 321;
      if (name === "__errno") return () => ({ readS32: () => 0 });
      throw new Error("unexpected native function: " + name);
    },
    send(message) {
      messages.push(message);
    },
    console: { log() {} },
  };
  context.globalThis = context;
  vm.runInNewContext(source, context, { filename: "frida_seccomp_guard.js" });

  assert.equal(messages.length, 1, arch + " must report bootstrap readiness");
  assert.equal(messages[0].type, "frida-seccomp-ready");
  assert.equal(messages[0].filter_result, 0);

  const filter = allocations[0];
  const instructionCount = filter.length / 8;
  assert.ok(instructionCount > 0, arch + " filter must be nonempty");
  const last = (instructionCount - 1) * 8;
  assert.equal(filter.readUInt16LE(last), 0x06, arch + " must end in BPF_RET");
  assert.equal(
    filter.readUInt32LE(last + 4),
    0x7fff0000,
    arch + " must default to SECCOMP_RET_ALLOW",
  );

  for (let index = 0; index < instructionCount; index++) {
    const offset = index * 8;
    if (filter.readUInt16LE(offset) !== 0x15) continue;
    const jt = filter.readUInt8(offset + 2);
    const jf = filter.readUInt8(offset + 3);
    assert.ok(index + 1 + jt < instructionCount, arch + " jt target is in range");
    assert.ok(index + 1 + jf < instructionCount, arch + " jf target is in range");
  }

  return { filter, instructionCount };
}

function runFilter(filter, instructionCount, data) {
  let accumulator = 0;
  for (let pc = 0; pc < instructionCount; ) {
    const offset = pc * 8;
    const code = filter.readUInt16LE(offset);
    const jt = filter.readUInt8(offset + 2);
    const jf = filter.readUInt8(offset + 3);
    const value = filter.readUInt32LE(offset + 4);

    if (code === 0x20) {
      if (value === 0) accumulator = data.nr;
      else if (value === 4) accumulator = data.arch;
      else if (value >= 16 && (value - 16) % 8 === 0) {
        accumulator = data.args[(value - 16) / 8] >>> 0;
      } else {
        throw new Error("unsupported BPF absolute load at offset " + value);
      }
      pc++;
    } else if (code === 0x15) {
      pc += 1 + (accumulator === value ? jt : jf);
    } else if (code === 0x06) {
      return value;
    } else {
      throw new Error("unsupported BPF opcode 0x" + code.toString(16));
    }
  }
  throw new Error("BPF program terminated without BPF_RET");
}

for (const arch of ["arm64", "arm", "x64"]) {
  const { filter, instructionCount } = runForArch(arch);
  if (arch === "arm64") {
    const arm64 = 0xc00000b7;
    const allow = 0x7fff0000;
    const errnoSuccess = 0x00050000;
    const run = (nr, args) =>
      runFilter(filter, instructionCount, { nr, arch: arm64, args });

    assert.equal(
      run(134, [11, 0x1000]),
      errnoSuccess,
      "non-null rt_sigaction(SIGSEGV, act) keeps Frida's installed handler",
    );
    assert.equal(
      run(134, [11, 0]),
      allow,
      "rt_sigaction(SIGSEGV, NULL, oldact) can query the installed handler",
    );
    assert.equal(
      run(134, [10, 0x1000]),
      allow,
      "rt_sigaction for signals other than SIGSEGV remains allowed",
    );
    assert.equal(run(94, [1]), errnoSuccess, "exit_group(1) is suppressed");
    assert.equal(run(94, [127]), errnoSuccess, "exit_group(127) is suppressed");
    assert.equal(run(94, [0]), allow, "other exit_group statuses remain allowed");
  }
}

console.log("seccomp guard BPF layout and behavior passed for arm64, arm, and x64");
