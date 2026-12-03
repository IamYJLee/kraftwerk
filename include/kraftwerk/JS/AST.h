//===- AST.h - JavaScript syntax tree (ESTree-shaped) ------------*- C++ -*-===//
//
// The tree the JavaScript front end parses into: ESTree node types
// (https://github.com/estree/estree) with source ranges. A node has a type,
// flags, up to four child slots (a, b, c, d), two child lists and string /
// number payloads; which slot holds what depends on the type (table below,
// and `forEachField` in AST.cpp, which writes the ESTree JSON from it and is
// the reference for the mapping). Nodes live in an arena owned by `AST`.
//
//   Program                 list: body; str: sourceType
//   Identifier              str: name (escapes decoded)
//   PrivateIdentifier       str: name (without #)
//   Literal                 op: LiteralKind; str: raw; ustr: string value;
//                           num: number value
//   TemplateLiteral         list: quasis; list2: expressions
//   TemplateElement         str: raw; ustr: cooked; kCookedInvalid; kTail
//   TaggedTemplateExpression a: tag; b: quasi
//   ExpressionStatement     a: expression; kDirective, str: directive
//   BlockStatement          list: body          StaticBlock: list: body
//   EmptyStatement, DebuggerStatement, ThisExpression, Super
//   WithStatement           a: object; d: body
//   ReturnStatement         a: argument (or null)
//   LabeledStatement        a: label; d: body
//   Break/ContinueStatement a: label (or null)
//   IfStatement             a: test; b: consequent; c: alternate
//   SwitchStatement         a: discriminant; list: cases
//   SwitchCase              a: test (null: default); list: consequent
//   ThrowStatement          a: argument
//   TryStatement            a: block; b: handler; c: finalizer
//   CatchClause             a: param (or null); d: body
//   While/DoWhileStatement  a: test; d: body
//   ForStatement            a: init; b: test; c: update; d: body
//   ForIn/ForOfStatement    a: left; b: right; d: body; kAwait (for-of)
//   FunctionDeclaration/Expression, ArrowFunctionExpression
//                           a: id; list: params; d: body; kGenerator,
//                           kAsync, kExpression (arrow with an expression body)
//   VariableDeclaration     list: declarations; str: kind
//   VariableDeclarator      a: id; b: init
//   ClassDeclaration/Expression a: id; b: superClass; d: body (ClassBody)
//   ClassBody               list: body
//   MethodDefinition        a: key; b: value; str: kind; kStatic, kComputed
//   PropertyDefinition      a: key; b: value; kStatic, kComputed
//   ArrayExpression         list: elements (null: hole)
//   ObjectExpression        list: properties
//   Property                a: key; b: value; str: kind; kMethod,
//                           kShorthand, kComputed
//   Unary/UpdateExpression  a: argument; str: operator; kPrefix
//   Binary/Logical/AssignmentExpression a: left; b: right; str: operator
//   ConditionalExpression   a: test; b: consequent; c: alternate
//   CallExpression          a: callee; list: arguments; kOptional
//   NewExpression           a: callee; list: arguments
//   MemberExpression        a: object; b: property; kComputed, kOptional
//   ChainExpression         a: expression
//   SequenceExpression      list: expressions
//   Yield/AwaitExpression   a: argument; kDelegate (yield*)
//   SpreadElement, RestElement a: argument
//   ArrayPattern            list: elements    ObjectPattern: list: properties
//   AssignmentPattern       a: left; b: right
//   MetaProperty            a: meta; b: property
//   ImportExpression        a: source; b: options
//   ImportDeclaration       list: specifiers; a: source; list2: attributes
//   ImportAttribute         a: key; b: value
//   ImportSpecifier         a: imported; b: local
//   ImportDefault/NamespaceSpecifier b: local
//   ExportNamedDeclaration  a: declaration; list: specifiers; b: source;
//                           list2: attributes
//   ExportSpecifier         a: local; b: exported
//   ExportDefaultDeclaration a: declaration
//   ExportAllDeclaration    a: exported (or null); b: source; list2: attributes
//
//===----------------------------------------------------------------------===//

#ifndef KRAFTWERK_JS_AST_H
#define KRAFTWERK_JS_AST_H

#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/raw_ostream.h"

#include <cstdint>
#include <deque>
#include <string>
#include <vector>

namespace kraftwerk::js {

enum class NodeType : uint8_t {
#define JS_NODE(N) N,
#include "kraftwerk/JS/Nodes.def"
};

const char *nodeTypeName(NodeType t);

enum class LiteralKind : uint8_t { String, Number, Boolean, Null, RegExp, BigInt };

enum NodeFlags : uint16_t {
  kComputed = 1 << 0,
  kOptional = 1 << 1,
  kPrefix = 1 << 2,
  kStatic = 1 << 3,
  kGenerator = 1 << 4,
  kAsync = 1 << 5,
  kShorthand = 1 << 6,
  kMethod = 1 << 7,
  kDelegate = 1 << 8,
  kTail = 1 << 9,
  kAwait = 1 << 10,
  kExpression = 1 << 11,
  kDirective = 1 << 12,
  kCookedInvalid = 1 << 13,
  kParenthesized = 1 << 14, // written in parentheses (not in ESTree)
  kSynthetic = 1 << 15,     // made by a pass (a block that may be unwrapped)
};

struct Node {
  NodeType type;
  uint8_t op = 0;     // Literal: LiteralKind
  uint16_t flags = 0;
  uint32_t start = 0, end = 0; // byte offsets in the source
  Node *a = nullptr, *b = nullptr, *c = nullptr, *d = nullptr;
  std::vector<Node *> list, list2;
  std::string str;     // name, raw, operator, kind (see the table)
  std::u16string ustr; // a string literal's value, a template's cooked text
  double num = 0;

  bool is(NodeType t) const { return type == t; }
  bool has(uint16_t f) const { return (flags & f) != 0; }
  LiteralKind literalKind() const { return LiteralKind(op); }
};

/// A parsed program: the nodes (arena) and the source they point into.
class AST {
public:
  Node *make(NodeType t, uint32_t start = 0) {
    nodes.emplace_back();
    Node *n = &nodes.back();
    n->type = t;
    n->start = n->end = start;
    return n;
  }
  Node *root = nullptr;
  std::string source;
  size_t size() const { return nodes.size(); }

  /// Line and column (1-based; columns in bytes) of a byte offset.
  std::pair<unsigned, unsigned> lineColumn(uint32_t offset) const;

private:
  std::deque<Node> nodes;
  mutable std::vector<uint32_t> lineStarts; // built on first use
};

/// ESTree JSON of the tree (types, fields, values; positions as start/end
/// byte offsets when `positions`).
void writeESTree(llvm::raw_ostream &os, const Node *n, bool positions = false);

/// A canonical one-line-per-node form for comparing trees with other
/// parsers (tests: utils/js-oracle.mjs writes the same from Babel): no
/// positions, null / false / empty-list fields left out, numbers in
/// JavaScript's Number::toString form, strings with every non-ASCII or
/// control unit as \uXXXX.
void writeCanonical(llvm::raw_ostream &os, const Node *n);

/// JavaScript's Number.prototype.toString() (radix 10).
std::string numberToString(double d);

/// UTF-8 (lone surrogates as WTF-8) from UTF-16 code units.
std::string toUTF8(const std::u16string &s);

/// Visits a node's children (slots and lists, in source order where it
/// matters to scope analysis and printing: as `forEachField` lists them).
void forEachChild(const Node *n, llvm::function_ref<void(Node *)> fn);

} // namespace kraftwerk::js

#endif
