#!/usr/bin/env python3
"""Re-encode a Mach-O file's chained fixups in another pointer format.

    macho-rechain.py IN OUT FORMAT [--auth]

IN must use DYLD_CHAINED_PTR_64 (format 2, what ld64.lld emits). FORMAT is
6 (DYLD_CHAINED_PTR_64_OFFSET, Apple's ld64 default for apps), 1
(DYLD_CHAINED_PTR_ARM64E), 9 (ARM64E_USERLAND) or 12 (ARM64E_USERLAND24).
With --auth, arm64e rebases become authenticated rebases (key IA, no
diversity). The file is otherwise unchanged: the re-encoded fixups decode to
the same pointers and imports, so a loader that understands FORMAT sees the
same program (test/Lift/macho.test checks Kraftwerk's decoder this way;
Apple's toolchains are not available on Linux).
"""
import struct
import sys


def main():
    src, dst, fmt = sys.argv[1], sys.argv[2], int(sys.argv[3])
    auth = "--auth" in sys.argv[4:]
    if fmt not in (1, 6, 9, 12):
        sys.exit("FORMAT must be 6, 1, 9 or 12")
    d = bytearray(open(src, "rb").read())
    if struct.unpack_from("<I", d, 0)[0] != 0xFEEDFACF:
        sys.exit("not a 64-bit little-endian Mach-O file")
    ncmds = struct.unpack_from("<I", d, 16)[0]
    off, base, segs, fixups = 32, None, [], None
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", d, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            vmaddr, vmsize, fileoff, filesize = struct.unpack_from("<QQQQ", d, off + 24)
            segs.append((vmaddr, vmsize, fileoff, filesize))
            if fileoff == 0 and filesize:
                base = vmaddr
        elif cmd == 0x80000034:  # LC_DYLD_CHAINED_FIXUPS
            fixups = struct.unpack_from("<I", d, off + 8)[0]
        off += size
    if fixups is None or base is None:
        sys.exit("no chained fixups")

    def file_offset(vm):
        for vmaddr, vmsize, fileoff, filesize in segs:
            if vmaddr <= vm < vmaddr + filesize:
                return fileoff + vm - vmaddr
        sys.exit("pointer at %#x is not in the file" % vm)

    arm64e = fmt in (1, 9, 12)
    starts = fixups + struct.unpack_from("<I", d, fixups + 4)[0]
    for i in range(struct.unpack_from("<I", d, starts)[0]):
        info = struct.unpack_from("<I", d, starts + 4 + 4 * i)[0]
        if not info:
            continue
        sseg = starts + info
        page_size, pformat = struct.unpack_from("<HH", d, sseg + 4)
        seg_offset = struct.unpack_from("<Q", d, sseg + 8)[0]
        page_count = struct.unpack_from("<H", d, sseg + 20)[0]
        if pformat != 2:
            sys.exit("segment %d uses format %d, not 2" % (i, pformat))
        struct.pack_into("<H", d, sseg + 6, fmt)
        for p in range(page_count):
            start = struct.unpack_from("<H", d, sseg + 22 + 2 * p)[0]
            if start == 0xFFFF:
                continue
            at = base + seg_offset + p * page_size + start
            while True:
                fo = file_offset(at)
                v = struct.unpack_from("<Q", d, fo)[0]
                nxt = (v >> 51) & 0xFFF  # 4-byte strides
                bind = v >> 63
                if arm64e:
                    if nxt & 1:
                        sys.exit("odd chain stride at %#x" % at)
                    n = (nxt // 2) & 0x7FF  # 8-byte strides
                    if bind:
                        ordinal, addend = v & 0xFFFFFF, (v >> 24) & 0xFF
                        if fmt != 12 and ordinal > 0xFFFF:
                            sys.exit("import ordinal too large for format %d" % fmt)
                        w = (1 << 62) | ordinal | (addend << 32) | (n << 51)
                    else:
                        target, high8 = v & 0xFFFFFFFFF, (v >> 36) & 0xFF
                        if auth:
                            w = (1 << 63) | ((target - base) & 0xFFFFFFFF) | (n << 51)
                        else:
                            t = target - base if fmt in (9, 12) else target
                            w = t | (high8 << 43) | (n << 51)
                else:  # 6: offsets instead of addresses
                    if bind:
                        w = v
                    else:
                        target, high8 = v & 0xFFFFFFFFF, (v >> 36) & 0xFF
                        w = (target - base) | (high8 << 36) | (nxt << 51)
                struct.pack_into("<Q", d, fo, w)
                if not nxt:
                    break
                at += nxt * 4
    open(dst, "wb").write(d)


main()
