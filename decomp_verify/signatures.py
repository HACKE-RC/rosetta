"""C function signature parser and code extractor backed by tree-sitter-c.

Supports:
- Primitive scalars, void, C strings (char *), 1D typed arrays (+ paired length), scalar out-pointers
- Pointer returns: char *, scalar * (paired with out_size ptr OR heap/identity-inferred),
  char ** (paired with out_size ptr OR heap/identity-inferred), scalar ** (+ return_size ptr)
- Multi-level pointers: char ** string arrays, char *dict[][K] pair arrays, int **/float ** 2D grids,
  jagged 2D arrays (int **lst, int lst_size, int *row_sizes), int **/char *** out-array ptrs,
  void-function output buffer arrays (OUT_BUF_ARRAY)
- User-defined C structs (`struct Foo *`, `const struct Foo *`, `Foo *`, value `struct Foo`) parsed from `extra_deps`
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import tree_sitter_c as tsc
from tree_sitter import Language, Parser

C_LANGUAGE = Language(tsc.language())
_PARSER = Parser(C_LANGUAGE)


class ParamKind(str, Enum):
    SCALAR = "scalar"
    CSTR = "cstr"
    ARRAY = "array"
    OUT_PTR = "out_ptr"
    OUT_BUF_ARRAY = "out_buf_array"
    CSTR_ARRAY = "cstr_array"
    CSTR_PAIR_ARRAY = "cstr_pair_array"
    OUT_ARRAY_PTR = "out_array_ptr"
    OUT_CSTR_ARRAY_PTR = "out_cstr_array_ptr"
    GRID_2D = "grid_2d"
    JAGGED_2D = "jagged_2d"
    STRUCT_PTR = "struct_ptr"
    STRUCT_VAL = "struct_val"


class ReturnKind(str, Enum):
    VOID = "void"
    SCALAR = "scalar"
    CSTR = "cstr"
    SCALAR_ARRAY = "scalar_array"
    SCALAR_ARRAY_HEAP = "scalar_array_heap"
    CSTR_ARRAY = "cstr_array"
    CSTR_ARRAY_HEAP = "cstr_array_heap"
    SCALAR_2D_ARRAY = "scalar_2d_array"


# Normalized primitive scalar types we can serialize/deserialize cleanly
SCALAR_TYPES = {
    "bool", "_Bool",
    "char", "signed char", "unsigned char",
    "short", "short int", "signed short", "signed short int",
    "unsigned short", "unsigned short int",
    "int", "signed", "signed int",
    "unsigned", "unsigned int",
    "long", "long int", "signed long", "signed long int",
    "unsigned long", "unsigned long int",
    "long long", "long long int", "signed long long", "signed long long int",
    "unsigned long long", "unsigned long long int",
    "float", "double",
    "int8_t", "uint8_t", "int16_t", "uint16_t",
    "int32_t", "uint32_t", "int64_t", "uint64_t",
    "size_t", "ssize_t", "ptrdiff_t", "intptr_t", "uintptr_t",
}

INT_LEN_TYPES = {
    "int", "signed", "signed int", "unsigned", "unsigned int",
    "long", "long int", "unsigned long", "unsigned long int",
    "size_t", "ssize_t", "int32_t", "uint32_t", "int64_t", "uint64_t",
    "short", "unsigned short", "int16_t", "uint16_t",
}

FLOAT_TYPES = {"float", "double"}

LEN_NAME_HINTS = {
    "n", "len", "length", "size", "sz", "cnt", "count", "num", "elems",
    "nelems", "num_elems", "arr_len", "buf_len", "buflen", "cap", "capacity",
    "dim", "width", "rows", "cols", "m", "k", "n1", "n2", "size1", "size2",
    "lst_size", "ext_count", "operato_size", "operand_size",
}

OUT_LEN_NAME_HINTS = {
    "out_size", "outsize", "returnsize", "return_size", "ret_size", "retsize",
    "out_count", "outcount", "group_count", "new_size", "newsize", "out_len",
    "outlen", "res_size", "ressize", "n_out", "num_out", "count", "size", "len",
}


@dataclass
class StructField:
    name: str
    base_type: str
    is_pointer: bool = False
    is_const: bool = False
    fixed_len: Optional[int] = None
    len_field_name: Optional[str] = None  # paired length field inside the same struct


@dataclass
class StructSpec:
    name: str          # lookup key, e.g. "Packet" or "struct Packet"
    c_type: str        # exact C type spelling for declarations, e.g. "struct Packet" or "Packet"
    fields: list[StructField] = field(default_factory=list)


@dataclass
class ArgSpec:
    name: str
    c_type: str               # e.g. "int", "const char *", "double *", "struct Buf *"
    base_type: str            # e.g. "int", "char", "double", "struct Buf"
    kind: ParamKind
    is_const: bool = False
    is_pointer: bool = False
    ptr_depth: int = 0
    len_param_idx: Optional[int] = None       # ARRAY / CSTR_ARRAY / CSTR_PAIR_ARRAY length param index
    out_len_param_idx: Optional[int] = None   # OUT_ARRAY_PTR / OUT_CSTR_ARRAY_PTR / OUT_BUF_ARRAY length-out param idx
    rows_param_idx: Optional[int] = None      # GRID_2D / JAGGED_2D rows param idx
    cols_param_idx: Optional[int] = None      # GRID_2D cols param idx (optional; if None square rows x rows)
    row_sizes_param_idx: Optional[int] = None # JAGGED_2D int *row_sizes param idx
    linked_arr_param_idx: Optional[int] = None  # OUT_BUF_ARRAY linked input ARRAY param idx
    inner_cols: Optional[int] = None          # CSTR_PAIR_ARRAY inner dimension (e.g. 2 for char *dict[][2])
    fixed_len: Optional[int] = None           # static array length e.g. int a[16]
    struct_key: Optional[str] = None          # key into FuncSignature.structs
    is_out_cstr: bool = False                 # True when non-const char * is a 256-byte zeroed output buffer


def _raw_header_has_nonvoid_params(raw_header: str) -> bool:
    """Return True if raw_header contains a parameter list with non-empty, non-'void' content."""
    if not raw_header or "(" not in raw_header or ")" not in raw_header:
        return False
    start = raw_header.find("(")
    end = raw_header.rfind(")")
    if end <= start:
        return False
    inner = raw_header[start + 1 : end].strip()
    if not inner:
        return False
    if re.fullmatch(r"void", inner):
        return False
    return True


def _prototype_from_raw_header(raw_header: str, orig_name: str, new_name: str) -> str:
    """Derive a clean C prototype from raw_header, replacing only the function name with new_name."""
    hdr = re.sub(r"\s+", " ", (raw_header or "").strip())
    # Strip leading storage-class / inline specifiers so `extern <proto>;` is valid C
    hdr = re.sub(r"^(?:(?:static|inline|__inline|__inline__|extern|__attribute__\s*\(\([^)]*\)\))\s+)+", "", hdr)
    if not hdr:
        return f"int {new_name}(void)"
    if orig_name and new_name != orig_name:
        src = f"{hdr} {{}}".encode("utf-8", errors="replace")
        tree = _PARSER.parse(src)
        fdecl = _find_func_declarator(tree.root_node)
        replaced = False
        if fdecl is not None:
            inner = fdecl.child_by_field_name("declarator")
            if inner is not None and inner.type == "identifier":
                found_name = src[inner.start_byte:inner.end_byte].decode("utf-8", "ignore")
                if found_name == orig_name:
                    hdr_b = hdr.encode("utf-8", errors="replace")
                    if inner.end_byte <= len(hdr_b):
                        out_b = bytearray(hdr_b)
                        out_b[inner.start_byte:inner.end_byte] = new_name.encode("utf-8")
                        hdr = out_b.decode("utf-8", errors="replace")
                        replaced = True
        if not replaced:
            hdr = re.sub(rf"\b{re.escape(orig_name)}(?=\s*\()", new_name, hdr, count=1)
    return hdr.strip()


@dataclass
class FuncSignature:
    name: str
    return_type: str
    params: list[ArgSpec] = field(default_factory=list)
    supported: bool = True
    unsupported_reason: str = ""
    raw_header: str = ""
    return_kind: ReturnKind = ReturnKind.SCALAR
    return_base_type: str = ""
    ret_len_param_idx: Optional[int] = None
    structs: dict[str, StructSpec] = field(default_factory=dict)

    def c_prototype(self, func_name: Optional[str] = None) -> str:
        fn = func_name or self.name
        if (not self.supported) or (not self.params and _raw_header_has_nonvoid_params(self.raw_header)):
            if self.raw_header and self.raw_header.strip():
                return _prototype_from_raw_header(self.raw_header, self.name, fn)
        if not self.params:
            return f"{self.return_type} {fn}(void)"
        p_strs = []
        for i, p in enumerate(self.params):
            pname = p.name or f"arg{i}"
            const_pfx = "const " if p.is_const else ""
            if p.kind == ParamKind.CSTR_PAIR_ARRAY:
                cols = p.inner_cols or 2
                p_strs.append(f"{const_pfx}{p.base_type} *{pname}[][{cols}]")
            elif p.ptr_depth > 0:
                stars = "*" * p.ptr_depth
                p_strs.append(f"{const_pfx}{p.base_type} {stars}{pname}")
            elif p.is_pointer:
                p_strs.append(f"{const_pfx}{p.base_type} *{pname}")
            else:
                p_strs.append(f"{const_pfx}{p.base_type} {pname}")
        return f"{self.return_type} {fn}({', '.join(p_strs)})"


def _normalize_type_tokens(raw: str) -> tuple[str, bool]:
    """Strip qualifiers like const/restrict/volatile/static/inline and normalize whitespace."""
    tokens = raw.replace("*", " * ").split()
    is_const = "const" in tokens
    drop = {"const", "volatile", "restrict", "__restrict", "__restrict__", "static", "inline", "__inline", "extern", "register"}
    kept = [t for t in tokens if t not in drop]
    norm = " ".join(kept)
    norm = re.sub(r"\s*\*\s*", " *", norm).strip()
    return norm, is_const


def _extract_declarator_info(node, src: bytes) -> tuple[str, int, Optional[int], bool, list[Optional[int]]]:
    """Return (name, ptr_depth, array_fixed_len, is_func_ptr, array_dims) from a C declarator node.

    `array_dims` is ordered left-to-right matching C syntax (e.g. `char *dict[][2]` -> `[None, 2]`).
    """
    ptr_depth = 0
    is_func_ptr = False
    name = ""
    array_dims: list[Optional[int]] = []

    def walk(n):
        nonlocal ptr_depth, is_func_ptr, name
        t = n.type
        if t == "pointer_declarator" or t == "abstract_pointer_declarator":
            ptr_depth += 1
            for c in n.children:
                if c.type not in ("*", "type_qualifier"):
                    walk(c)
        elif t == "array_declarator" or t == "abstract_array_declarator":
            ptr_depth += 1
            dim_val: Optional[int] = None
            inner_child = None
            for c in n.children:
                if c.type == "number_literal":
                    try:
                        dim_val = int(src[c.start_byte:c.end_byte].decode("utf-8", "ignore"), 0)
                    except ValueError:
                        pass
                elif c.type not in ("[", "]", "type_qualifier", "static"):
                    inner_child = c
            # Walk inner declarator FIRST so outer array_declarator dims appear in C left-to-right order
            if inner_child is not None:
                walk(inner_child)
            array_dims.append(dim_val)
        elif t == "function_declarator" or t == "abstract_function_declarator":
            is_func_ptr = True
        elif t == "parenthesized_declarator":
            for c in n.children:
                if c.type not in ("(", ")"):
                    walk(c)
        elif t in ("identifier", "field_identifier"):
            name = src[n.start_byte:n.end_byte].decode("utf-8", "ignore")
        else:
            for c in n.children:
                walk(c)

    if node is not None:
        walk(node)
    fixed_len = array_dims[0] if array_dims else None
    return name, ptr_depth, fixed_len, is_func_ptr, array_dims


def _parse_struct_body(body_node, src: bytes) -> Optional[list[StructField]]:
    """Parse fields inside a C field_declaration_list; return None if unsupported fields exist."""
    fields: list[StructField] = []
    for child in body_node.children:
        if child.type != "field_declaration":
            continue
        ft_node = child.child_by_field_name("type")
        if ft_node is None:
            return None
        ft_raw = src[ft_node.start_byte:ft_node.end_byte].decode("utf-8", "ignore")
        base_norm, is_const = _normalize_type_tokens(ft_raw)
        if base_norm not in SCALAR_TYPES:
            # Unsupported nested struct / union / enum / unknown typedef inside struct
            return None
        full_raw = src[child.start_byte:child.end_byte].decode("utf-8", "ignore")
        if "const" in full_raw.split():
            is_const = True

        # A field_declaration can have one or more declarators (e.g. `int x, y;`)
        decls = [c for c in child.children if c.type in (
            "field_identifier", "pointer_declarator", "array_declarator", "parenthesized_declarator"
        )]
        if not decls:
            return None
        for d in decls:
            fname, pdepth, flen, is_fp, adims = _extract_declarator_info(d, src)
            if is_fp or not fname or pdepth > 1 or len(adims) > 1:
                return None
            # Distinguish fixed array `char buf[32]` vs pointer `char *buf`
            is_arr_decl = (d.type == "array_declarator")
            if is_arr_decl:
                if flen is None or flen <= 0 or flen > 256:
                    return None
                fields.append(StructField(
                    name=fname,
                    base_type=base_norm,
                    is_pointer=False,
                    is_const=is_const,
                    fixed_len=flen,
                ))
            else:
                fields.append(StructField(
                    name=fname,
                    base_type=base_norm,
                    is_pointer=(pdepth == 1),
                    is_const=is_const,
                    fixed_len=None,
                ))
    if not fields:
        return None

    # Pair pointer fields with integer length fields inside the same struct
    claimed: set[str] = set()
    for i, f in enumerate(fields):
        if not f.is_pointer:
            continue
        for j in (i + 1, i - 1, *range(len(fields))):
            if j == i or not (0 <= j < len(fields)):
                continue
            cand = fields[j]
            if cand.name in claimed or cand.is_pointer or cand.fixed_len is not None:
                continue
            if cand.base_type in INT_LEN_TYPES:
                lname = cand.name.lower()
                if (
                    lname in LEN_NAME_HINTS
                    or lname.endswith("_len")
                    or lname.endswith("_size")
                    or lname.startswith("len")
                    or lname.startswith("cap")
                    or lname.startswith("avail")
                ):
                    f.len_field_name = cand.name
                    claimed.add(cand.name)
                    break
    return fields


def parse_struct_defs(code: str) -> dict[str, StructSpec]:
    """Extract simple C struct and typedef-struct definitions from C source/headers."""
    if not code or "struct" not in code:
        return {}
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    out: dict[str, StructSpec] = {}

    def visit(n):
        if n.type == "type_definition":
            t_node = n.child_by_field_name("type")
            d_node = n.child_by_field_name("declarator")
            if t_node is not None and t_node.type == "struct_specifier" and d_node is not None:
                body = t_node.child_by_field_name("body")
                if body is not None:
                    fields = _parse_struct_body(body, src)
                    if fields is not None:
                        alias = src[d_node.start_byte:d_node.end_byte].decode("utf-8", "ignore").strip()
                        if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", alias):
                            out[alias] = StructSpec(name=alias, c_type=alias, fields=fields)
                        tag_node = t_node.child_by_field_name("name")
                        if tag_node is not None:
                            tag = src[tag_node.start_byte:tag_node.end_byte].decode("utf-8", "ignore").strip()
                            if tag:
                                key = f"struct {tag}"
                                out[key] = StructSpec(name=key, c_type=key, fields=fields)
            return
        if n.type == "struct_specifier":
            tag_node = n.child_by_field_name("name")
            body = n.child_by_field_name("body")
            if tag_node is not None and body is not None:
                fields = _parse_struct_body(body, src)
                if fields is not None:
                    tag = src[tag_node.start_byte:tag_node.end_byte].decode("utf-8", "ignore").strip()
                    if tag:
                        key = f"struct {tag}"
                        out[key] = StructSpec(name=key, c_type=key, fields=fields)
            return
        for c in n.children:
            visit(c)

    visit(tree.root_node)
    return out


def _is_static_func_node(fn_node, src: bytes) -> bool:
    for c in fn_node.children:
        if c.type == "storage_class_specifier":
            if src[c.start_byte:c.end_byte].decode("utf-8", "ignore").strip() == "static":
                return True
        elif c.type == "compound_statement":
            break
    return False


def _find_target_func_node(root, src: bytes, target_name: Optional[str] = None):
    """Find the target function_definition node (or last non-static non-main function_definition)."""
    funcs = []

    def visit(n):
        if n.type == "function_definition":
            decl = n.child_by_field_name("declarator")
            fname = _get_func_name_from_decl(decl, src)
            funcs.append((fname, _is_static_func_node(n, src), n))
            return
        for c in n.children:
            visit(c)

    visit(root)
    if not funcs:
        return None
    if target_name:
        for fname, _, node in funcs:
            if fname == target_name:
                return node
    non_main = [(fn, is_st, nd) for fn, is_st, nd in funcs if fn != "main"]
    if non_main:
        non_static = [(fn, nd) for fn, is_st, nd in non_main if not is_st]
        if non_static:
            return non_static[-1][1]
        return non_main[-1][2]
    return funcs[-1][2]


def _get_func_name_from_decl(decl, src: bytes) -> str:
    if decl is None:
        return ""
    if decl.type == "function_declarator":
        inner = decl.child_by_field_name("declarator")
        if inner and inner.type == "identifier":
            return src[inner.start_byte:inner.end_byte].decode("utf-8", "ignore")
    for c in decl.children:
        res = _get_func_name_from_decl(c, src)
        if res:
            return res
    return ""


def _find_func_declarator(node):
    if node is None:
        return None
    if node.type == "function_declarator":
        return node
    for c in node.children:
        r = _find_func_declarator(c)
        if r is not None:
            return r
    return None


def _is_out_len_param(p: ArgSpec, *, allow_fixed: bool = False) -> bool:
    if p.ptr_depth != 1 or p.is_const or (not allow_fixed and p.fixed_len is not None) or p.base_type not in INT_LEN_TYPES:
        return False
    lname = p.name.lower()
    return (
        lname in OUT_LEN_NAME_HINTS
        or "out" in lname
        or "ret" in lname
        or "return" in lname
        or "count" in lname
        or "size" in lname
        or "len" in lname
    )


def _is_row_sizes_param(p: ArgSpec) -> bool:
    if p.ptr_depth != 1 or p.base_type not in INT_LEN_TYPES:
        return False
    lname = p.name.lower()
    return (
        "row_size" in lname
        or "rowsizes" in lname
        or "row_len" in lname
        or "rowlens" in lname
        or "col_size" in lname
        or "colsizes" in lname
    )


def parse_c_signature(
    code: str,
    target_name: Optional[str] = None,
    extra_deps: str = "",
) -> Optional[FuncSignature]:
    """Parse a C function definition into a typed FuncSignature (including rich pointer/struct ABIs)."""
    structs = parse_struct_defs((extra_deps or "") + "\n" + (code or ""))
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    fn_node = _find_target_func_node(tree.root_node, src, target_name=target_name)
    if fn_node is None:
        return None

    type_node = fn_node.child_by_field_name("type")
    decl_node = fn_node.child_by_field_name("declarator")
    if type_node is None or decl_node is None:
        return None

    # Count pointer stars on return type (pointer_declarator wrapping function_declarator)
    ret_ptrs = 0
    cur = decl_node
    while cur is not None and cur.type == "pointer_declarator":
        ret_ptrs += 1
        cur = cur.child_by_field_name("declarator")

    ret_raw = src[type_node.start_byte:type_node.end_byte].decode("utf-8", "ignore")
    ret_base, ret_is_const = _normalize_type_tokens(ret_raw)
    if ret_ptrs > 0:
        const_pfx = "const " if ret_is_const else ""
        ret_norm = f"{const_pfx}{ret_base} {'*' * ret_ptrs}"
    else:
        ret_norm = ret_base

    fdecl = _find_func_declarator(decl_node)
    if fdecl is None:
        return None
    fname = _get_func_name_from_decl(fdecl, src)
    if not fname:
        return None

    body_node = fn_node.child_by_field_name("body")
    header_end = body_node.start_byte if body_node else fn_node.end_byte
    raw_header = src[fn_node.start_byte:header_end].decode("utf-8", "ignore").strip()

    sig = FuncSignature(
        name=fname,
        return_type=ret_norm,
        raw_header=raw_header,
        return_base_type=ret_base,
        structs=structs,
    )

    # Detect function returning a function pointer (e.g. `int (*ret_fp(int a, int b))(int)`)
    fdecl_inner = fdecl.child_by_field_name("declarator")
    if fdecl_inner is not None and fdecl_inner.type != "identifier":
        sig.supported = False
        sig.unsupported_reason = "complex return declarator (e.g. function pointer return)"
        return sig

    # Determine return kind (defer unsupported exit until after parameter list is parsed)
    needs_ret_len = False
    ret_supported = True
    if ret_ptrs == 0 and ret_base == "void":
        sig.return_kind = ReturnKind.VOID
    elif ret_ptrs == 0 and ret_base in SCALAR_TYPES:
        sig.return_kind = ReturnKind.SCALAR
    elif ret_ptrs == 1 and ret_base == "char":
        sig.return_kind = ReturnKind.CSTR
    elif ret_ptrs == 1 and ret_base in SCALAR_TYPES:
        sig.return_kind = ReturnKind.SCALAR_ARRAY
        needs_ret_len = True
    elif ret_ptrs == 2 and ret_base == "char":
        sig.return_kind = ReturnKind.CSTR_ARRAY
        needs_ret_len = True
    elif ret_ptrs == 2 and ret_base in SCALAR_TYPES:
        sig.return_kind = ReturnKind.SCALAR_2D_ARRAY
        needs_ret_len = True
    else:
        ret_supported = False
        sig.supported = False
        sig.unsupported_reason = f"unsupported return type: {ret_norm}"

    plist = fdecl.child_by_field_name("parameters")
    raw_params: list[ArgSpec] = []
    explicit_fixed_len_idxs: set[int] = set()
    if plist is None:
        sig.params = raw_params
        if ret_supported and needs_ret_len:
            if sig.return_kind == ReturnKind.SCALAR_ARRAY:
                sig.return_kind = ReturnKind.SCALAR_ARRAY_HEAP
            elif sig.return_kind == ReturnKind.CSTR_ARRAY:
                sig.return_kind = ReturnKind.CSTR_ARRAY_HEAP
            else:
                sig.supported = False
                sig.unsupported_reason = f"pointer return without out_size param: {ret_norm}"
        return sig

    for child in plist.children:
        if child.type == "variadic_parameter":
            sig.supported = False
            sig.unsupported_reason = "variadic function"
            sig.params = raw_params
            return sig
        if child.type != "parameter_declaration":
            continue
        pt_node = child.child_by_field_name("type")
        pd_node = child.child_by_field_name("declarator")
        if pt_node is None:
            continue
        p_raw = src[pt_node.start_byte:pt_node.end_byte].decode("utf-8", "ignore")
        full_p_raw = src[child.start_byte:child.end_byte].decode("utf-8", "ignore")
        base_norm, is_const = _normalize_type_tokens(p_raw)
        if "const" in full_p_raw.split():
            is_const = True

        pname, ptr_depth, fixed_len, is_func_ptr, array_dims = _extract_declarator_info(pd_node, src)
        if is_func_ptr:
            sig.supported = False
            sig.unsupported_reason = "function pointer parameter"
            sig.params = raw_params
            return sig

        # Handle f(void)
        if base_norm == "void" and ptr_depth == 0 and not pname:
            continue

        # Check struct parameter
        if base_norm in structs:
            if ptr_depth == 0:
                raw_params.append(ArgSpec(
                    name=pname or f"arg{len(raw_params)}",
                    c_type=base_norm,
                    base_type=base_norm,
                    kind=ParamKind.STRUCT_VAL,
                    is_const=is_const,
                    is_pointer=False,
                    ptr_depth=0,
                    struct_key=base_norm,
                ))
                continue
            elif ptr_depth == 1:
                raw_params.append(ArgSpec(
                    name=pname or f"arg{len(raw_params)}",
                    c_type=f"{'const ' if is_const else ''}{base_norm} *",
                    base_type=base_norm,
                    kind=ParamKind.STRUCT_PTR,
                    is_const=is_const,
                    is_pointer=True,
                    ptr_depth=1,
                    struct_key=base_norm,
                ))
                continue
            else:
                sig.supported = False
                sig.unsupported_reason = f"multi-level struct pointer: {base_norm} {'*' * ptr_depth}"
                sig.params = raw_params
                return sig

        if base_norm == "void" and ptr_depth == 1:
            raw_params.append(ArgSpec(
                name=pname or f"arg{len(raw_params)}",
                c_type=f"{'const ' if is_const else ''}void *",
                base_type="void",
                kind=ParamKind.ARRAY,
                is_const=is_const,
                is_pointer=True,
                ptr_depth=1,
                fixed_len=fixed_len,
            ))
            sig.supported = False
            sig.unsupported_reason = "unsupported param base type: void"
            continue

        if base_norm not in SCALAR_TYPES:
            sig.supported = False
            sig.unsupported_reason = f"unsupported param base type: {base_norm}"
            sig.params = raw_params
            return sig

        # Handle `char *dict[][2]` (1 star + 2 array dims where inner dim is known positive int)
        if (
            base_norm == "char"
            and ptr_depth == 3
            and len(array_dims) == 2
            and array_dims[1] is not None
            and array_dims[1] > 0
        ):
            inner_c = array_dims[1]
            raw_params.append(ArgSpec(
                name=pname or f"arg{len(raw_params)}",
                c_type=f"{'const ' if is_const else ''}char *(*)[{inner_c}]",
                base_type="char",
                kind=ParamKind.CSTR_PAIR_ARRAY,
                is_const=is_const,
                is_pointer=True,
                ptr_depth=3,
                inner_cols=inner_c,
                fixed_len=array_dims[0],
            ))
            continue

        if ptr_depth == 0:
            raw_params.append(ArgSpec(
                name=pname or f"arg{len(raw_params)}",
                c_type=base_norm,
                base_type=base_norm,
                kind=ParamKind.SCALAR,
                is_const=is_const,
                is_pointer=False,
                ptr_depth=0,
            ))
        elif ptr_depth == 1:
            c_type = f"{'const ' if is_const else ''}{base_norm} *"
            kind = ParamKind.CSTR if base_norm == "char" and fixed_len is None else ParamKind.ARRAY
            if fixed_len is not None:
                explicit_fixed_len_idxs.add(len(raw_params))
            raw_params.append(ArgSpec(
                name=pname or f"arg{len(raw_params)}",
                c_type=c_type,
                base_type=base_norm,
                kind=kind,
                is_const=is_const,
                is_pointer=True,
                ptr_depth=1,
                fixed_len=fixed_len,
            ))
        elif ptr_depth == 2:
            c_type = f"{'const ' if is_const else ''}{base_norm} **"
            lname = (pname or "").lower()
            if base_norm == "char":
                kind = ParamKind.CSTR_ARRAY
            elif (not is_const) and any(h in lname for h in ("out", "res", "ret")):
                kind = ParamKind.OUT_ARRAY_PTR
            else:
                kind = ParamKind.GRID_2D
            raw_params.append(ArgSpec(
                name=pname or f"arg{len(raw_params)}",
                c_type=c_type,
                base_type=base_norm,
                kind=kind,
                is_const=is_const,
                is_pointer=True,
                ptr_depth=2,
                fixed_len=fixed_len,
            ))
        elif ptr_depth == 3 and base_norm == "char" and not is_const and fixed_len is None and not array_dims:
            raw_params.append(ArgSpec(
                name=pname or f"arg{len(raw_params)}",
                c_type="char ***",
                base_type="char",
                kind=ParamKind.OUT_CSTR_ARRAY_PTR,
                is_const=False,
                is_pointer=True,
                ptr_depth=3,
            ))
        else:
            sig.supported = False
            sig.unsupported_reason = f"multi-level pointer: {base_norm} {'*' * ptr_depth}"
            sig.params = raw_params
            return sig

    if not ret_supported:
        sig.params = raw_params
        return sig

    # Pass 1: Claim explicit out-length pointer for pointer returns (`int *`, `float *`, `char **`, `int **`)
    claimed_out_len_idxs: set[int] = set()
    if needs_ret_len:
        # Prefer last matching out-len pointer parameter (C convention: `int *out_size` at end)
        ret_len_idx = None
        for idx in range(len(raw_params) - 1, -1, -1):
            if _is_out_len_param(raw_params[idx]):
                ret_len_idx = idx
                break
        if ret_len_idx is not None:
            raw_params[ret_len_idx].kind = ParamKind.OUT_PTR
            sig.ret_len_param_idx = ret_len_idx
            claimed_out_len_idxs.add(ret_len_idx)
        elif sig.return_kind == ReturnKind.SCALAR_ARRAY:
            # No out_size param: infer length via input-pointer identity or heap allocation size
            sig.return_kind = ReturnKind.SCALAR_ARRAY_HEAP
        elif sig.return_kind == ReturnKind.CSTR_ARRAY:
            # No out_size param: infer length via input-pointer identity or heap allocation size
            sig.return_kind = ReturnKind.CSTR_ARRAY_HEAP
        else:
            sig.supported = False
            sig.unsupported_reason = f"pointer return without out_size param: {ret_norm}"
            sig.params = raw_params
            return sig

    # Pass 2: Pair OUT_ARRAY_PTR / OUT_CSTR_ARRAY_PTR with out-len pointer params
    for i, p in enumerate(raw_params):
        if p.kind == ParamKind.OUT_ARRAY_PTR:
            found = None
            for cand_idx in (i + 1, i - 1, *range(len(raw_params) - 1, -1, -1)):
                if 0 <= cand_idx < len(raw_params) and cand_idx != i and cand_idx not in claimed_out_len_idxs:
                    if _is_out_len_param(raw_params[cand_idx]):
                        found = cand_idx
                        break
            if found is None:
                sig.supported = False
                sig.unsupported_reason = f"out array ptr without out_size param: {p.c_type}"
                sig.params = raw_params
                return sig
            p.out_len_param_idx = found
            raw_params[found].kind = ParamKind.OUT_PTR
            claimed_out_len_idxs.add(found)
        elif p.kind == ParamKind.OUT_CSTR_ARRAY_PTR:
            found = None
            for cand_idx in (i + 1, i - 1, *range(len(raw_params) - 1, -1, -1)):
                if 0 <= cand_idx < len(raw_params) and cand_idx != i and cand_idx not in claimed_out_len_idxs:
                    if _is_out_len_param(raw_params[cand_idx]):
                        found = cand_idx
                        break
            if found is not None:
                p.out_len_param_idx = found
                raw_params[found].kind = ParamKind.OUT_PTR
                claimed_out_len_idxs.add(found)
            elif sig.return_kind == ReturnKind.SCALAR and sig.return_base_type in INT_LEN_TYPES:
                # e.g. `int func0(char **strings, int count, const char *prefix, char ***out)` -> return value is length
                p.out_len_param_idx = None
            else:
                sig.supported = False
                sig.unsupported_reason = "char *** out without length param or int return"
                sig.params = raw_params
                return sig

    # Pass 3: Pair 1D ARRAY, CSTR_ARRAY, CSTR_PAIR_ARRAY, GRID_2D, and JAGGED_2D with length/dimension params
    claimed_len_idxs: set[int] = set()
    claimed_row_sizes_idxs: set[int] = set()
    for i, p in enumerate(raw_params):
        if p.kind == ParamKind.GRID_2D:
            # Find 1 or 2 adjacent scalar int dimensions (rows, cols) or square N
            dims: list[int] = []
            for cand_idx in range(i + 1, min(len(raw_params), i + 3)):
                if cand_idx not in claimed_len_idxs and raw_params[cand_idx].kind == ParamKind.SCALAR:
                    if raw_params[cand_idx].base_type in INT_LEN_TYPES:
                        lname = raw_params[cand_idx].name.lower()
                        if lname in ("rows", "cols", "n", "m", "row", "col", "size", "dim", "lst_size", "height", "width"):
                            dims.append(cand_idx)
            if not dims:
                sig.supported = False
                sig.unsupported_reason = f"2D grid without dimension params: {p.c_type}"
                sig.params = raw_params
                return sig
            # Check for jagged 2D array (`int **lst, int lst_size, int *row_sizes`)
            rs_idx = None
            for cand_j, other in enumerate(raw_params):
                if cand_j != i and cand_j not in claimed_out_len_idxs and cand_j not in claimed_row_sizes_idxs:
                    if _is_row_sizes_param(other):
                        rs_idx = cand_j
                        break
            if rs_idx is not None:
                p.kind = ParamKind.JAGGED_2D
                p.rows_param_idx = dims[0]
                p.row_sizes_param_idx = rs_idx
                claimed_len_idxs.add(dims[0])
                claimed_row_sizes_idxs.add(rs_idx)
                continue
            p.rows_param_idx = dims[0]
            claimed_len_idxs.add(dims[0])
            if len(dims) >= 2:
                p.cols_param_idx = dims[1]
                claimed_len_idxs.add(dims[1])
            continue

        if p.kind in (ParamKind.CSTR_ARRAY, ParamKind.CSTR_PAIR_ARRAY):
            paired_idx = None
            # Prefer exact prefix match (e.g. operato -> operato_size) or adjacent length param
            pname_low = p.name.lower()
            candidates = [i + 1, i - 1] + [j for j in range(len(raw_params)) if j not in (i, i + 1, i - 1)]
            for cand_idx in candidates:
                if 0 <= cand_idx < len(raw_params) and cand_idx not in claimed_len_idxs:
                    cp = raw_params[cand_idx]
                    if cp.kind == ParamKind.SCALAR and cp.base_type in INT_LEN_TYPES:
                        lname = cp.name.lower()
                        if (
                            (pname_low and lname.startswith(pname_low[:4]) and ("size" in lname or "len" in lname or "count" in lname))
                            or (abs(cand_idx - i) == 1 and (
                                lname in LEN_NAME_HINTS or lname.endswith("_len") or lname.endswith("_size") or lname.endswith("_count")
                            ))
                        ):
                            paired_idx = cand_idx
                            break
            if paired_idx is not None:
                p.len_param_idx = paired_idx
                claimed_len_idxs.add(paired_idx)
            elif p.fixed_len is None:
                p.fixed_len = 4
            continue

        if (
            i in claimed_row_sizes_idxs
            or p.ptr_depth != 1
            or p.fixed_len is not None
            or p.kind in (ParamKind.OUT_PTR, ParamKind.STRUCT_PTR)
        ):
            continue

        # In void functions, if a non-const output scalar ptr is immediately followed by an unclaimed
        # `int *size` / `int *out_size` param (e.g. `void func0(int n, int *out, int *size)`),
        # keep it unpaired here so Pass 4 promotes it to OUT_BUF_ARRAY + OUT_PTR length.
        pname_low = p.name.lower()
        if (
            sig.return_kind == ReturnKind.VOID
            and p.base_type != "char"
            and not p.is_const
            and any(h in pname_low for h in ("out", "res", "ret", "dst"))
            and (i + 1) < len(raw_params)
            and (i + 1) not in claimed_out_len_idxs
            and _is_out_len_param(raw_params[i + 1])
        ):
            p.kind = ParamKind.OUT_PTR
            continue

        # Standard 1D pointer parameter pairing
        paired_idx = None
        # Check immediate neighbors first, then prefix-matched length param (e.g. `operand` + `operand_size`)
        cand_order = [i + 1, i - 1] + [j for j in range(len(raw_params)) if j not in (i, i + 1, i - 1)]
        for cand_idx in cand_order:
            if 0 <= cand_idx < len(raw_params) and cand_idx not in claimed_len_idxs:
                cp = raw_params[cand_idx]
                if cp.kind == ParamKind.SCALAR and cp.base_type in INT_LEN_TYPES:
                    lname = cp.name.lower()
                    is_adj = abs(cand_idx - i) == 1
                    is_pref = bool(pname_low) and len(pname_low) >= 3 and lname.startswith(pname_low[:4]) and (
                        "size" in lname or "len" in lname or "count" in lname
                    )
                    if p.base_type == "char":
                        is_char_len = (
                            lname in ("len", "length", "size", "sz", "buf_len", "buflen", "cap", "capacity", "nbytes")
                            or lname.endswith("_len")
                            or lname.endswith("_size")
                            or lname.startswith("len")
                        )
                        if is_pref or (is_adj and is_char_len):
                            paired_idx = cand_idx
                            break
                    elif is_pref or (is_adj and (
                        lname in LEN_NAME_HINTS
                        or lname.endswith("_len")
                        or lname.endswith("_size")
                        or lname.endswith("_count")
                        or lname.startswith("len")
                        or lname.startswith("num_")
                        or (cand_idx == i + 1)
                    )):
                        paired_idx = cand_idx
                        break
        if paired_idx is not None:
            p.kind = ParamKind.ARRAY
            p.len_param_idx = paired_idx
            claimed_len_idxs.add(paired_idx)
        elif p.base_type == "char":
            # Keep CSTR (output CSTR buffer flag resolved in Pass 4)
            p.kind = ParamKind.CSTR
        else:
            lname = p.name.lower()
            if any(h in lname for h in ("out", "res", "ret", "dst", "val")) and not p.is_const:
                p.kind = ParamKind.OUT_PTR
            else:
                p.kind = ParamKind.ARRAY
                p.fixed_len = 64

    # Pass 4: Promote void-function output scalar arrays from OUT_PTR -> OUT_BUF_ARRAY
    # and flag non-const char * output buffers (e.g. caller-allocated string buffers).
    if sig.return_kind == ReturnKind.VOID:
        for i, p in enumerate(raw_params):
            if (
                p.kind == ParamKind.OUT_PTR
                and i not in claimed_out_len_idxs
                and not p.is_const
                and p.base_type != "char"
                and p.fixed_len is None
            ):
                # Subcase 4a: paired with a following out-length pointer (`int *out, int *size`)
                if (
                    (i + 1) < len(raw_params)
                    and (i + 1) not in claimed_out_len_idxs
                    and (i + 1) not in claimed_row_sizes_idxs
                    and (i + 1) not in explicit_fixed_len_idxs
                    and raw_params[i + 1].len_param_idx is None
                    and _is_out_len_param(raw_params[i + 1], allow_fixed=True)
                ):
                    p.kind = ParamKind.OUT_BUF_ARRAY
                    p.out_len_param_idx = i + 1
                    raw_params[i + 1].kind = ParamKind.OUT_PTR
                    raw_params[i + 1].fixed_len = None
                    claimed_out_len_idxs.add(i + 1)
                    continue
                # Subcase 4b: paired with another input ARRAY param (`void func0(int *nums, int size, int *out)`)
                linked_idx = None
                for j, other in enumerate(raw_params):
                    if j != i and j not in claimed_row_sizes_idxs and other.kind == ParamKind.ARRAY:
                        if other.len_param_idx is not None:
                            linked_idx = j
                            break
                        if linked_idx is None:
                            linked_idx = j
                if linked_idx is not None:
                    p.kind = ParamKind.OUT_BUF_ARRAY
                    p.linked_arr_param_idx = linked_idx

    has_const_cstr_input = any(
        o.kind == ParamKind.CSTR and o.is_const for o in raw_params
    )
    for p in raw_params:
        if p.kind == ParamKind.CSTR and not p.is_const:
            lname = p.name.lower()
            if any(h in lname for h in ("out", "dst", "dest", "res", "buf")) or (
                sig.return_kind == ReturnKind.VOID and has_const_cstr_input
            ):
                p.is_out_cstr = True

    sig.params = raw_params
    return sig


def _strip_c_comments_and_literals(code: str) -> str:
    """Strip C comments and string/char literals for lightweight brace/syntax heuristics."""
    s = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    s = re.sub(r"//[^\n]*", " ", s)
    s = re.sub(r'"(?:\\.|[^"\\])*"', '""', s)
    s = re.sub(r"'(?:\\.|[^'\\])*'", "''", s)
    return s


def _strip_bare_fences(code: str) -> str:
    """Strip any bare leading/trailing markdown ``` fence tags cleanly."""
    s = (code or "").strip()
    s = re.sub(r"^\s*```[ \t]*[A-Za-z0-9_+#.-]*[ \t]*(?:\r?\n|$)", "", s)
    s = re.sub(r"^\s*```[ \t]*", "", s)
    s = re.sub(r"(?:\r?\n)?[ \t]*```[ \t]*$", "", s)
    return s.strip()


def is_truncated_c(code: str) -> bool:
    """Return True if non-empty C code appears truncated (unbalanced `{` > `}` or trailing syntax error / unclosed compound_statement)."""
    if not code or not code.strip():
        return False
    stripped = _strip_c_comments_and_literals(code)
    if stripped.count("{") > stripped.count("}"):
        return True
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    if not tree.root_node.has_error:
        return False
    rlen = len(code.rstrip().encode("utf-8", errors="replace"))
    unclosed_compound = False
    trailing_error = False

    def walk(n):
        nonlocal unclosed_compound, trailing_error
        if unclosed_compound or trailing_error:
            return
        if n.type == "compound_statement":
            if not n.children or n.children[-1].type != "}" or n.children[-1].is_missing:
                unclosed_compound = True
                return
        if n.type == "ERROR" or n.is_missing:
            if n.end_byte >= rlen:
                trailing_error = True
                return
        for c in n.children:
            walk(c)

    walk(tree.root_node)
    return unclosed_compound or trailing_error


def _collect_defined_func_names(root, src: bytes) -> list[str]:
    names: list[str] = []

    def walk(n):
        if n.type == "function_definition":
            decl = n.child_by_field_name("declarator")
            fname = _get_func_name_from_decl(decl, src)
            if fname:
                names.append(fname)
            return
        for c in n.children:
            walk(c)

    walk(root)
    return names


def _rank_c_candidate(code: str, idx: int, target_name: Optional[str]) -> tuple[int, int, int, int, int, int]:
    """Rank candidate C blocks using tree-sitter: (matches_target, has_func, 1 - has_error, balanced_braces, len, idx)."""
    src = code.encode("utf-8", errors="replace")
    tree = _PARSER.parse(src)
    fnames = _collect_defined_func_names(tree.root_node, src)
    has_func = 1 if fnames else 0
    matches_target = 1 if (target_name and target_name in fnames) else 0
    no_error = 0 if tree.root_node.has_error else 1
    stripped = _strip_c_comments_and_literals(code)
    n_open = stripped.count("{")
    n_close = stripped.count("}")
    balanced_braces = 1 if (n_open > 0 and n_open == n_close) else 0
    return (matches_target, has_func, no_error, balanced_braces, len(code), idx)


def extract_c_code(text: str, *, target_name: Optional[str] = None) -> str:
    """Extract clean C code from an LLM completion (strips thinking blocks and closed/unclosed markdown fences)."""
    if not text:
        return ""
    if "<|content_thinking|>" in text:
        if "<|content_text|>" in text:
            text = text.rsplit("<|content_text|>", 1)[1]
        else:
            return ""

    # Strip closed <think>...</think> and <reasoning>...</reasoning> blocks
    cleaned = re.sub(r"<think\b[^>]*>.*?</think>", "", text, flags=re.S | re.I)
    cleaned = re.sub(r"<reasoning\b[^>]*>.*?</reasoning>", "", cleaned, flags=re.S | re.I)
    # If an orphan closing </think> or </reasoning> remains (implicit open in prompt), keep what follows
    m_close = list(re.finditer(r"</(?:think|reasoning)>", cleaned, flags=re.I))
    if m_close:
        cleaned = cleaned[m_close[-1].end() :]
    # Strip any unclosed trailing <think> or <reasoning> block (e.g. hit max_tokens mid-thinking)
    cleaned = re.sub(r"<(?:think|reasoning)\b[^>]*>.*\Z", "", cleaned, flags=re.S | re.I)
    cleaned = re.sub(r"<\|[^|]+\|>", "", cleaned).strip()
    if not cleaned:
        return ""

    # Extract BOTH closed fences AND any unclosed trailing opening fence
    candidates: list[str] = []
    closed_re = re.compile(r"```[ \t]*[A-Za-z0-9_+#.-]*[ \t]*\r?\n(.*?)```", re.S)
    last_end = 0
    for m in closed_re.finditer(cleaned):
        body = _strip_bare_fences(m.group(1))
        if body:
            candidates.append(body)
        last_end = m.end()

    # Check tail after the last closed fence for an unclosed opening fence (truncated output)
    tail = cleaned[last_end:]
    m_open = re.search(r"```[ \t]*[A-Za-z0-9_+#.-]*[ \t]*\r?\n(.*)\Z", tail, flags=re.S)
    if m_open:
        body = _strip_bare_fences(m_open.group(1))
        if body:
            candidates.append(body)
    elif not candidates:
        # Handle single-line closed fence like ```c int f(){return 0;}```
        for m in re.finditer(r"```[ \t]*(?:[A-Za-z0-9_+#.-]+[ \t]+)?(.*?)```", cleaned, flags=re.S):
            body = _strip_bare_fences(m.group(1))
            if body:
                candidates.append(body)

    if candidates:
        best_idx = max(
            range(len(candidates)),
            key=lambda i: _rank_c_candidate(candidates[i], i, target_name),
        )
        return candidates[best_idx]

    bare = _strip_bare_fences(cleaned)
    if not bare:
        return ""
    if "{" in bare and "}" in bare:
        stripped = _strip_c_comments_and_literals(bare)
        # Only trim trailing prose after the last `}` if braces are balanced (don't slice truncated code!)
        if stripped.count("{") <= stripped.count("}"):
            last_brace = bare.rfind("}")
            return bare[: last_brace + 1].strip()
    return bare
