# Security review: questions, findings, status

Kraftwerk reads hostile binaries by design, and Kraftwerk Studio is a local
HTTP server that can open and read any file its user can read. The review
below is a list of questions an attacker would ask, each checked against
the code. Rerun it when the loaders, the server or the agent change.

## 1. Can a crafted binary crash or hang the loader, or make it read and write out of bounds?

The loaders parse attacker-controlled offsets and counts.

- **Mach-O (new, 2026-12-03).** Fuzzed: 3,610 mutated copies of the test
  binaries (load commands and `__LINKEDIT` corrupted: fixups, symbols,
  strings, export trie; arm64, x86-64, iOS, every chained pointer format),
  `kraftwerk-lift --list-functions` on each with a time limit. Found and
  fixed:
  - **Segfault in LLVM's export-trie parser** (`ExportEntry::pushNode`) on a
    corrupt trie. Kraftwerk now walks the trie itself: bounds-checked ULEB
    reads, a depth limit and a visited set (a trie that points back into
    itself terminates).
  - **Process abort** (`report_fatal_error`) from
    `MachOObjectFile::getSymbolByIndex` on an out-of-range index in the
    indirect symbol table. The index is checked against the symbol table
    first.
  - **Out-of-bounds read** in the AArch64 PLT-stub scan
    (`addImportThunksA64`, also used for ELF): overlapping sections left
    fewer bytes than the scan assumed. `word()` returns 0 past the end and
    the scan checks the length.
  - **Unbounded loops and allocations from file counts** in the chained
    fixups decoder (segment count, import count, page count, chain length):
    each is bounded by the fixup data's size or the page size.
  After the fixes: 0 crashes, 0 hangs in all 3,610 cases.
- **ELF and PE.** Not fuzzed yet. Same approach applies (open item).
- **JavaScript** (`lib/JS`, Studio's JavaScript sessions): parsed; never
  run by an engine. String-array decoding runs the obfuscator's decoders in
  Kraftwerk's own interpreter (`lib/JS/Interpreter.cpp`). It has no host
  access: no node, files, network or timers, and built-ins are its own.
  Limits:
  - 200M steps per call and 2G in all;
  - 2M allocations;
  - 16M-character strings;
  - 10000 nested calls, on the 1 GB large stack.
  Recursion, endless loops and string doubling are cut off
  (`test/Inputs/js/hostile-decoders.js`). The parser has a nesting limit and a tree-depth limit, and tree
  consumers run with a large stack. Fuzzed: 1,500 mutated files through
  parse, scope analysis, printing and re-parsing; no crash, hang or tree
  change.
- **Rule for new loader code:** every count and offset read from the file is
  bounded by the data it indexes before it drives a loop or an allocation,
  and every byte read goes through a bounds-checked accessor. LLVM's object
  readers are not hardened against hostile input; check indices before
  calling APIs that abort on bad ones.

## 2. Can a web page drive the Studio server?

The server listens on 127.0.0.1, but the user's browser can reach that
address from any page.

- **Found:** no `Host` or `Origin` checks, and request bodies were parsed
  as JSON whatever their content type. Any page could send "simple"
  cross-site POSTs (no CORS preflight): open an arbitrary local file
  (`/api/open`), point the agent at an attacker's endpoint
  (`/api/agent/config`), run agent tools, write files (`/api/upload`,
  `/api/patch`, `/api/extra`). With DNS rebinding (an attacker host name
  resolving to 127.0.0.1) the page becomes same-origin and can also read
  the responses, including the bytes of any file it had Studio open
  (`/api/bytes`).
- **Fixed:** a pre-routing check on every request. The `Host` header must
  name this server (127.0.0.1, localhost, [::1] or `--host`, with the port),
  which defeats DNS rebinding. A state-changing request (POST/PUT/DELETE)
  that carries an `Origin` must come from this server's origin. curl and
  the tools send no `Origin` and are unaffected. Checked by hand:
  same-origin 200, curl 200, cross-site POST 403, foreign Host 403.
- **Open: other local users.** There is no authentication: on a machine
  shared with other accounts, any local user can use the API on
  127.0.0.1 and read files as the Studio user. Fix: a per-run token (printed
  in the URL, kept in a cookie), as Jupyter does. Not done because it
  changes how Studio is opened.
- **Open: `--host` other than loopback** exposes the API to the network
  (the server warns). With a token this would become safe enough for a
  trusted LAN.

## 3. Can text inside a binary steer the agent (prompt injection)?

Strings, symbol names and comments from the binary reach the model.

- **What the agent can do:** read and analyse (disassemble, lift, search,
  xrefs, emulate in Unicorn, run the PE loader in Unicorn, compile LLVM IR
  to assembly) and annotate the project database (`rename`, `comment`,
  `define_data`). No tool writes files outside the project database,
  reaches the network or runs commands.
- **Impact of an injection:** misleading names and comments, wasted
  model time, and a crash of the server if the model feeds LLVM IR that
  trips an LLVM assertion in `compile_llvm` (denial of service only).
- **Rule for new tools:** a tool that writes files, opens network
  connections or executes host code needs an explicit confirmation in the
  UI, not just the model's decision.

## 4. Does any tool run the analysed binary's code on the host?

- **`emulate`, `run_loader`, `--emulate-loader`:** Unicorn (a CPU
  emulator); the binary's code never runs on the host CPU.
- **`kraftwerk-difftest`: yes, by design.** It compiles the lifted code
  and runs it natively (MLIR ExecutionEngine) with the image mapped at its
  real addresses, to compare it with Unicorn. A hostile binary's lifted
  code can write anywhere in the difftest process. Run the difftest only on
  binaries you trust, or inside a sandbox (container, VM, seccomp).
- **Studio and `kraftwerk-lift`:** never execute the binary.

## 5. What leaves the machine (CVE matching)

- `cve_lookup` / `cve_match` / the CVE pane fetch the advisory from
  api.osv.dev (only the id is sent) and the fix commit's patch. Fetching is
  restricted to https on api.osv.dev, github.com, gitlab.com and
  git.kernel.org (`fetchUrl` in lib/Service/CVE.cpp; redirects https only):
  an advisory's references must not make Kraftwerk request arbitrary or
  local addresses (SSRF). Other references are listed, not fetched.
- The id is checked (letters, digits, `-_.`, at most 64) before it becomes
  part of a URL. curl runs without a shell, with a size and time limit.
- Struct layouts without debug info fetch the fixed file and the headers it
  includes as raw files at the fix commit (the same allow-listed hosts,
  paths with `..` refused, at most a few dozen files of 2 MB). The source
  is parsed, never compiled or run; the parser was fuzzed (600 mutated
  headers x 4 paths: no crash, no hang). `KRAFTWERK_OFFLINE=1` stops all
  fetching.
- The package lookup reads the local dpkg database and runs `rpm -qf` /
  `pacman -Qo` (no shell, a time limit); nothing goes to the network.
- Local inputs (`advisory_file`, `patch_file`) must be `.json` / `.patch` /
  `.diff` files under 4 MB; they are parsed, not echoed whole. The agent
  can pass them too, so a hostile prompt could make it parse a local JSON
  or diff file and see parts of it in the tool output; nothing is sent
  anywhere.

## 6. Other checks

- **Uploads** (`/api/upload`): only the file's base name is kept, written
  to `~/.cache/kraftwerk/uploads`; no path escape.
- **Proof cache files** (`~/.cache/kraftwerk/proofs-v1.tsv`, shipped
  `share/kraftwerk/proofs-v1.tsv`): a corrupt or hostile cache file can
  make the prover accept a wrong verdict (a wrong lift), not run code. Its
  lines are parsed with bounds; whoever can write the file can already
  replace the binary.
- **Cache-Control:** static files are served with `no-cache` (no stale
  frontend after an update); not a security control.

## Open items

1. Per-run token for the Studio API (other local users; LAN use).
2. Fuzz the ELF and PE loaders and the DEX reader the same way.
3. Confirmation in the UI before any future agent tool that writes files,
   uses the network or executes code.
4. A warning from `kraftwerk-difftest` when the input is not one of the
   test inputs (it executes the lifted code natively).
