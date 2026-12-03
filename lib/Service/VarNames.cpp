//===- VarNames.cpp - User names for pseudo C variables -------------------===//
//
// See VarNames.h.
//
//===----------------------------------------------------------------------===//

#include "kraftwerk/Service/VarNames.h"

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"

#include <cctype>
#include <set>

using namespace llvm;
using namespace kraftwerk::service;

namespace {

bool identStart(char c) { return std::isalpha((unsigned char)c) || c == '_'; }
bool identChar(char c) { return std::isalnum((unsigned char)c) || c == '_'; }

/// Where the main function starts: the last line at column 0 that opens a
/// body ("T name(...) {"); helpers come before it.
size_t mainStart(StringRef text) {
  size_t best = StringRef::npos, pos = 0;
  while (pos < text.size()) {
    size_t eol = text.find('\n', pos);
    StringRef line = text.slice(pos, eol == StringRef::npos ? text.size() : eol);
    StringRef t = line.rtrim();
    if (!line.empty() && identStart(line[0]) && t.ends_with("{") && t.contains('(') &&
        !t.starts_with("struct ") && !t.starts_with("typedef "))
      best = pos;
    if (eol == StringRef::npos)
      break;
    pos = eol + 1;
  }
  return best;
}

/// The last identifier of a declarator ("uint8_t *p", "uint8_t buf[16]").
StringRef declName(StringRef d) {
  d = d.trim();
  if (size_t b = d.find('['); b != StringRef::npos)
    d = d.take_front(b).rtrim();
  size_t e = d.size();
  size_t s = e;
  while (s > 0 && identChar(d[s - 1]))
    --s;
  StringRef n = d.slice(s, e);
  return isCIdentifier(n) ? n : StringRef();
}

} // namespace

bool kraftwerk::service::isCIdentifier(StringRef s) {
  if (s.empty() || !identStart(s[0]))
    return false;
  for (char c : s)
    if (!identChar(c))
      return false;
  return true;
}

bool kraftwerk::service::isCReserved(StringRef s) {
  static const std::set<std::string> kw = {
      "auto", "break", "case", "char", "const", "continue", "default", "do", "double", "else", "enum",
      "extern", "float", "for", "goto", "if", "inline", "int", "long", "register", "restrict", "return",
      "short", "signed", "sizeof", "static", "struct", "switch", "typedef", "union", "unsigned", "void",
      "volatile", "while", "bool", "true", "false", "NULL", "_Bool", "__int128", "int8_t", "int16_t",
      "int32_t", "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t", "size_t", "uintptr_t",
      "intptr_t", "c", "UNSUPPORTED", "UNSUPPORTED_TYPE"};
  return kw.count(s.str()) > 0;
}

std::vector<std::string> kraftwerk::service::pseudoVariables(StringRef text) {
  std::vector<std::string> out;
  std::set<std::string> seen;
  auto add = [&](StringRef n) {
    if (!n.empty() && !isCReserved(n) && seen.insert(n.str()).second)
      out.push_back(n.str());
  };
  size_t start = mainStart(text);
  if (start == StringRef::npos)
    return out;
  StringRef body = text.drop_front(start);
  size_t eol = body.find('\n');
  StringRef sig = body.take_front(eol);
  // Parameters: between the signature's parentheses, split at top-level
  // commas.
  size_t lp = sig.find('('), rp = sig.rfind(')');
  if (lp != StringRef::npos && rp != StringRef::npos && rp > lp) {
    StringRef ps = sig.slice(lp + 1, rp);
    int depth = 0;
    size_t from = 0;
    for (size_t i = 0; i <= ps.size(); ++i) {
      if (i < ps.size()) {
        depth += ps[i] == '(' || ps[i] == '[' ? 1 : ps[i] == ')' || ps[i] == ']' ? -1 : 0;
        if (depth || ps[i] != ',')
          continue;
      }
      StringRef p = ps.slice(from, i).trim();
      if (p != "void" && p.contains(' '))
        add(declName(p));
      from = i + 1;
    }
  }
  // Declarations at the top of the body: "T a, b;", "uint8_t local_18[8];".
  if (eol != StringRef::npos) {
    SmallVector<StringRef> lines;
    body.drop_front(eol + 1).split(lines, '\n');
    for (StringRef l : lines) {
      StringRef t = l.trim();
      if (!t.ends_with(";") || t.contains('=') || t.contains('(') || !t.contains(' '))
        break;
      StringRef first = t.take_until([](char c) { return c == ' '; });
      if (first == "return" || first == "goto")
        break;
      // the type is everything up to the first declarator; declarators are
      // the comma-separated pieces (the first one carries the type)
      SmallVector<StringRef> decls;
      t.drop_back().split(decls, ',');
      for (StringRef d : decls)
        add(declName(d));
    }
  }
  // Stack slots wherever they appear.
  for (size_t i = 0; i < body.size();) {
    if (!identStart(body[i]) || (i && identChar(body[i - 1]))) {
      ++i;
      continue;
    }
    size_t j = i;
    while (j < body.size() && identChar(body[j]))
      ++j;
    StringRef id = body.slice(i, j);
    for (StringRef pre : {"local_", "arg_"})
      if (id.starts_with(pre) && id.size() > pre.size() &&
          all_of(id.drop_front(pre.size()), [](char c) { return isHexDigit(c); }))
        add(id);
    i = j;
  }
  return out;
}

std::map<std::string, std::string>
kraftwerk::service::planVarRenames(StringRef raw, const std::map<std::string, std::string> &current,
                                   const std::vector<std::pair<std::string, std::string>> &request,
                                   std::string &done, std::string &errors) {
  std::vector<std::string> vars = pseudoVariables(raw);
  // Every identifier of the main function: a new name must not clash.
  std::set<std::string> idents;
  size_t start = mainStart(raw);
  StringRef body = start == StringRef::npos ? raw : raw.drop_front(start);
  for (size_t i = 0; i < body.size();) {
    if (identStart(body[i]) && (i == 0 || !identChar(body[i - 1]))) {
      size_t j = i;
      while (j < body.size() && identChar(body[j]))
        ++j;
      idents.insert(body.slice(i, j).str());
      i = j;
    } else {
      ++i;
    }
  }
  std::map<std::string, std::string> next = current;
  for (const auto &[from, toIn] : request) {
    std::string to = StringRef(toIn).trim().str();
    std::string key;
    for (const auto &[pk, pn] : next)
      if (pn == from)
        key = pk;
    if (key.empty() && is_contained(vars, from))
      key = from;
    if (key.empty()) {
      errors += from + ": not a variable of this function (variables: ";
      for (size_t i = 0; i < vars.size() && i < 40; ++i) {
        auto it = next.find(vars[i]);
        errors += (i ? ", " : "") + (it == next.end() ? vars[i] : it->second);
      }
      errors += ")\n";
      continue;
    }
    if (to.empty() || to == key) {
      next.erase(key);
      done += from + " -> " + key + " (the printer's name)\n";
      continue;
    }
    if (!isCIdentifier(to) || isCReserved(to)) {
      errors += from + ": '" + to + "' is not a C identifier or is reserved\n";
      continue;
    }
    // After the rename no other identifier may show as `to`.
    bool clash = false;
    for (const std::string &id : idents) {
      auto it = next.find(id);
      clash |= id != key && (it == next.end() ? id : it->second) == to;
    }
    if (clash) {
      errors += from + ": '" + to + "' is already used in this function\n";
      continue;
    }
    next[key] = to;
    done += from + " -> " + to + "\n";
  }
  return next;
}

std::string kraftwerk::service::applyVarNames(StringRef text, const std::map<std::string, std::string> &names) {
  if (names.empty())
    return text.str();
  size_t start = mainStart(text);
  if (start == StringRef::npos)
    return text.str();
  std::string out = text.take_front(start).str();
  out.reserve(text.size() + 64);
  StringRef s = text.drop_front(start);
  size_t i = 0;
  while (i < s.size()) {
    char c = s[i];
    // comments
    if (c == '/' && i + 1 < s.size() && (s[i + 1] == '/' || s[i + 1] == '*')) {
      size_t e = s[i + 1] == '/' ? s.find('\n', i) : s.find("*/", i + 2);
      e = e == StringRef::npos ? s.size() : (s[i + 1] == '/' ? e : e + 2);
      out += s.slice(i, e);
      i = e;
      continue;
    }
    // string and character literals
    if (c == '"' || c == '\'') {
      size_t j = i + 1;
      while (j < s.size() && s[j] != c && s[j] != '\n')
        j += s[j] == '\\' ? 2 : 1;
      j = std::min(j + 1, s.size());
      out += s.slice(i, j);
      i = j;
      continue;
    }
    // numbers (0x1fu is one token)
    if (std::isdigit((unsigned char)c)) {
      size_t j = i;
      while (j < s.size() && identChar(s[j]))
        ++j;
      out += s.slice(i, j);
      i = j;
      continue;
    }
    if (identStart(c)) {
      size_t j = i;
      while (j < s.size() && identChar(s[j]))
        ++j;
      StringRef id = s.slice(i, j);
      // a field after . or -> is not a variable
      size_t k = out.size();
      while (k > 0 && out[k - 1] == ' ')
        --k;
      bool field = k > 0 && (out[k - 1] == '.' || (k > 1 && out[k - 1] == '>' && out[k - 2] == '-'));
      auto it = field ? names.end() : names.find(id.str());
      out += it == names.end() ? id.str() : it->second;
      i = j;
      continue;
    }
    out += c;
    ++i;
  }
  return out;
}
