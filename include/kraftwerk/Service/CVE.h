//===- CVE.h - Match a CVE's fix against a binary ---------------*- C++ -*-===//
//
// Given a CVE id: the advisory from OSV (affected package, versions, the
// fixing commit), the fix as a unified diff, and the evidence in the open
// binary: the library's name and version strings, the functions the fix
// changes (by symbol, else by the strings they reference), and in their
// lifted code the fingerprints only the fixed or only the vulnerable source
// has (constants, strings, calls). The verdict is "patched", "vulnerable",
// "unclear" or "unknown", always with the evidence; never a guess.
// See lib/Service/CVE.cpp.
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_SERVICE_CVE_H
#define KRAFTWERK_SERVICE_CVE_H

#include "llvm/ADT/StringRef.h"
#include "llvm/Support/Error.h"
#include "llvm/Support/JSON.h"

#include "kraftwerk/Service/DebugTypes.h"

#include <atomic>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

namespace kraftwerk::service {

class Session;

struct CveAdvisory {
  std::string id, summary, details;
  std::vector<std::string> aliases;
  struct Affected {
    std::string package, ecosystem;
    std::vector<std::string> introduced, fixed; // versions or commits
    std::vector<std::string> versions;          // listed affected versions
  };
  std::vector<Affected> affected;
  std::vector<std::string> fixUrls;   // references of type FIX
  std::vector<std::string> otherUrls; // the other references
};

/// An OSV record (https://ossf.github.io/osv-schema/).
llvm::Expected<CveAdvisory> parseOsv(llvm::StringRef json);

/// Downloads `url` with curl (at most `maxBytes`); never with
/// KRAFTWERK_OFFLINE set. Only https URLs on
/// api.osv.dev, github.com, gitlab.com and git.kernel.org are fetched: the
/// URLs come from advisories, which must not make Kraftwerk request
/// arbitrary (local) addresses.
llvm::Expected<std::string> fetchUrl(llvm::StringRef url,
                                     size_t maxBytes = 4u << 20);

/// The advisory for `id` (CVE-..., GHSA-..., OSV-...) from api.osv.dev.
llvm::Expected<CveAdvisory> fetchAdvisory(llvm::StringRef id);

/// The unified diff of a fix reference: GitHub / GitLab commit URLs (with
/// ".patch"); empty if the URL is not a commit Kraftwerk knows how to fetch.
std::string patchUrlFor(llvm::StringRef fixUrl);

struct PatchHunk {
  std::string file;
  std::string function; // from the hunk header ("@@ ... @@ int f(...)")
  std::string header;   // the hunk header's context (the function's signature line)
  std::string fixUrl;   // the commit the hunk comes from (for its source files)
  std::vector<std::string> added, removed, context;
  std::vector<std::string> lines; // the hunk as in the diff ("+...", "-...", " ...")
};

std::vector<PatchHunk> parsePatch(llvm::StringRef diff);

/// What only the fixed side (added lines) or only the vulnerable side
/// (removed lines) of a hunk has.
struct Fingerprints {
  std::set<int64_t> fixConsts, vulnConsts;
  std::set<std::string> fixStrings, vulnStrings;
  std::set<std::string> fixCalls, vulnCalls;
  std::set<std::string> strings; // every string literal of the hunk
  bool empty() const {
    return fixConsts.empty() && vulnConsts.empty() && fixStrings.empty() &&
           vulnStrings.empty() && fixCalls.empty() && vulnCalls.empty();
  }
};

Fingerprints fingerprints(const PatchHunk &hunk);

/// An operand of a guard: a constant, a parameter, or a field reached from
/// a pointer parameter (`b->len`, `b->hdr.len`, `b->hdr->len`).
struct GuardOperand {
  /// SizeofField: sizeof(param->path); SizeofType: sizeof(a basic type),
  /// `paramType` holding the type.
  enum Kind { Const, Param, Field, SizeofField, SizeofType } kind = Const;
  int param = -1;              // Param, Field: 0-based parameter index
  std::string paramType;       // the parameter's C type
  std::vector<PathStep> path;  // Field: the steps after the parameter
  uint64_t value = 0;          // Const
  std::string text;            // as written
};

/// One side of a guard: constant + sum of coeff * operand
/// (`b->len + n`, `off + 4`, `2 * count`, `sizeof(b->name) - 1`).
struct GuardExpr {
  std::vector<std::pair<GuardOperand, int64_t>> terms;
  int64_t constant = 0;
  std::string text;
  bool isConst() const {
    for (const auto &t : terms)
      if (t.first.kind != GuardOperand::Const)
        return false;
    return true;
  }
};

/// A check the fix adds that exits early: `if (len > 260) return ...;`,
/// `if (!p) goto err;`, `if (b->len + n > b->cap) return -1;`.
struct FixGuard {
  std::string text; // "b->len >= b->cap"
  std::string op;   // ">", ">=", "<", "<=", "==", "!="
  GuardExpr lhs, rhs;
};

std::vector<FixGuard> fixGuards(const PatchHunk &hunk);

/// The advisory and the fix's hunks: given as text (`advisoryText`,
/// `patchText`: a file the user picked in Studio), from local files (an OSV
/// .json, a .patch / .diff; at most 4 MB each) or fetched (the advisory for
/// `id` from OSV, the patches of its FIX commit references when
/// `fetchPatch`). `notes` collects what could not be fetched.
llvm::Error loadCveInputs(llvm::StringRef id, llvm::StringRef advisoryFile,
                          llvm::StringRef patchFile, bool fetchPatch,
                          CveAdvisory &adv, std::vector<PatchHunk> &hunks,
                          std::string &notes, llvm::StringRef advisoryText = {},
                          llvm::StringRef patchText = {});

/// The package a file belongs to, from the local package database (dpkg,
/// rpm, pacman), and the distribution (/etc/os-release).
struct InstalledPackage {
  std::string manager;   // "dpkg", "rpm", "pacman", or "given"
  std::string package;   // the binary package
  std::string source;    // the source package (dpkg: Source field), else = package
  std::string version;
  std::string distro;    // os-release ID ("debian", "ubuntu", "rocky", ...)
  std::string distroVersion; // os-release VERSION_ID
};

/// Looks the file up in the package database. KRAFTWERK_DPKG_ROOT and
/// KRAFTWERK_OS_RELEASE override /var/lib/dpkg and /etc/os-release (tests).
std::optional<InstalledPackage> installedPackage(llvm::StringRef path);

/// Distribution version order: dpkg's (epoch, upstream, revision; '~'
/// before anything) and rpm's; -1, 0, 1.
int compareDebianVersions(llvm::StringRef a, llvm::StringRef b);
int compareRpmVersions(llvm::StringRef a, llvm::StringRef b);

/// What the caller knows about the binary's package (overrides the lookup).
struct CvePackageHint {
  std::string package, version, ecosystem; // ecosystem as OSV names it ("Debian:12")
  /// A local checkout of the project at the fix (struct layouts are
  /// computed from its headers when the binary has no debug info); empty:
  /// fetched from the fix commit.
  std::string sourceDir;
};

/// Matches the advisory and its fix against the session's binary: a
/// readable report; `out` (if set) gets the same as JSON (verdict,
/// functions with addresses, evidence).
std::string matchCve(Session &session, const CveAdvisory &adv,
                     const std::vector<PatchHunk> &hunks,
                     const std::atomic<bool> *cancel = nullptr,
                     llvm::json::Object *out = nullptr,
                     const CvePackageHint &hint = {});

} // namespace kraftwerk::service

#endif
