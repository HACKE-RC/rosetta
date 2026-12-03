// Ghidra 12.2 Headless Java postScript: exports stripped-binary decompiled pseudo-C,
// ABI parameter register/storage mapping (param_regs), full .rodata constants (strings,
// IEEE-754 masks, scalar float/double, 16B SIMD vectors, static LUTs), compact stripped asm,
// stack-frame variable layout, and ISA arch as JSONL.
// Usage:
//   analyzeHeadless <proj_dir> <proj_name> -import <elf> -postScript GhidraExport.java <out.jsonl> <prefix> -deleteProject
//@category DecompRL

import ghidra.app.decompiler.DecompInterface;
import ghidra.app.decompiler.DecompileOptions;
import ghidra.app.decompiler.DecompileResults;
import ghidra.app.script.GhidraScript;
import ghidra.program.model.address.Address;
import ghidra.program.model.address.AddressSpace;
import ghidra.program.model.data.DataType;
import ghidra.program.model.listing.Data;
import ghidra.program.model.listing.Function;
import ghidra.program.model.listing.FunctionIterator;
import ghidra.program.model.listing.Instruction;
import ghidra.program.model.listing.InstructionIterator;
import ghidra.program.model.listing.StackFrame;
import ghidra.program.model.listing.Variable;
import ghidra.program.model.mem.Memory;
import ghidra.program.model.mem.MemoryBlock;
import ghidra.program.model.pcode.HighFunction;
import ghidra.program.model.pcode.HighSymbol;
import ghidra.program.model.pcode.LocalSymbolMap;
import ghidra.program.model.symbol.Reference;
import ghidra.program.model.symbol.Symbol;
import ghidra.program.model.symbol.SymbolIterator;
import ghidra.program.model.symbol.SymbolTable;
import java.io.BufferedWriter;
import java.io.FileWriter;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

public class GhidraExport extends GhidraScript {

    private static final int MAX_RODATA_ENTRIES = 24;
    private static final int MAX_STACK_ENTRIES = 16;
    private static final int MAX_ASM_INSNS = 120;
    private static final int MAX_ASM_CHARS = 3500;
    private static final int MAX_STR_LEN = 128;

    // Matches Ghidra pseudo-C data symbol identifiers referencing memory addresses.
    private static final Pattern PSEUDO_REF_PAT = Pattern.compile(
        "\\b((?:_?(?:DAT|FLOAT|DOUBLE|INT|UINT|LONG|ULONG|SHORT|USHORT|BYTE|CHAR|WORD|DWORD|QWORD|ARRAY|UNK)_"
        + "|_?[ufdilcbps]Ram"
        + "|PTR_(?:[A-Za-z0-9_]+_)?"
        + "|s_(?:[A-Za-z0-9_]+_)?)"
        + "([0-9a-fA-F]{6,16}))\\b"
    );

    private static String jsonEscape(String s) {
        if (s == null) return "";
        StringBuilder sb = new StringBuilder(s.length() + 16);
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '\\': sb.append("\\\\"); break;
                case '"':  sb.append("\\\""); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:
                    if (c < 0x20 || c == 0x7f) {
                        sb.append(String.format(Locale.US, "\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
            }
        }
        return sb.toString();
    }

    private static String quoteDisplayString(String s) {
        if (s.length() > MAX_STR_LEN) {
            s = s.substring(0, MAX_STR_LEN);
        }
        StringBuilder sb = new StringBuilder(s.length() + 4);
        sb.append('"');
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '\\': sb.append("\\\\"); break;
                case '"':  sb.append("\\\""); break;
                case '\n': sb.append("\\n"); break;
                case '\r': sb.append("\\r"); break;
                case '\t': sb.append("\\t"); break;
                default:   sb.append(c); break;
            }
        }
        sb.append('"');
        return sb.toString();
    }

    private static boolean isSkippedBlock(MemoryBlock blk) {
        if (blk == null || !blk.isInitialized() || blk.isExecute()) {
            return true;
        }
        String bname = blk.getName();
        if (bname == null) return true;
        boolean isRelRo = bname.equals(".data.rel.ro") || bname.startsWith(".data.rel.ro.");
        if (blk.isWrite() && !isRelRo) {
            return true;
        }
        if (bname.equals(".eh_frame") || bname.equals(".eh_frame_hdr")
            || bname.equals(".dynsym") || bname.equals(".dynstr")
            || bname.equals(".gnu.hash") || bname.equals(".hash")
            || bname.equals(".gnu.version") || bname.equals(".gnu.version_r") || bname.equals(".gnu.version_d")
            || bname.equals(".interp") || bname.equals(".rela.dyn") || bname.equals(".rela.plt")
            || bname.equals(".rel.dyn") || bname.equals(".rel.plt")
            || bname.equals(".dynamic") || bname.equals(".got") || bname.equals(".got.plt")
            || bname.equals(".plt") || bname.equals(".plt.got") || bname.equals(".plt.sec")
            || bname.equals(".init_array") || bname.equals(".fini_array")
            || bname.equals(".shstrtab") || bname.equals(".strtab") || bname.equals(".symtab")
            || bname.equals(".comment") || bname.equals("EXTERNAL")
            || bname.equals("_elfSectionHeaders") || bname.equals("_elfProgramHeaders")
            || bname.equals("Headers")
            || bname.startsWith(".note.") || bname.startsWith(".debug")) {
            return true;
        }
        return false;
    }

    private static final Pattern X86_ADDR_OP_PAT = Pattern.compile("0x[0-9a-fA-F]{4,}");

    private static boolean isNonStackMemOperand(String op) {
        if (op == null || !op.contains("[")) return false;
        String up = op.toUpperCase(Locale.US);
        if (up.contains("RSP") || up.contains("RBP") || up.contains("ESP") || up.contains("EBP")
            || up.contains("FS:") || up.contains("GS:") || up.contains("[SP")) {
            return false;
        }
        return X86_ADDR_OP_PAT.matcher(op).find();
    }

    /**
     * Filter out spurious Ghidra constant-propagator references attached to register-only
     * SIMD shuffles (e.g. PUNPCKLQDQ XMM0, XMM1) or stack stores (e.g. MOVAPS [RSP+0x30], XMM0).
     */
    private static boolean isDirectDataRef(Instruction ins, Reference ref, boolean isX86) {
        if (ref == null || ref.getReferenceType() == null) return false;
        if (ref.getReferenceType().isWrite() || ref.getReferenceType().isCall() || ref.getReferenceType().isJump()) {
            return false;
        }
        if (isX86) {
            int opIdx = ref.getOperandIndex();
            int nops = ins.getNumOperands();
            if (opIdx >= 0 && opIdx < nops) {
                return isNonStackMemOperand(ins.getDefaultOperandRepresentation(opIdx));
            }
            for (int i = 0; i < nops; i++) {
                if (isNonStackMemOperand(ins.getDefaultOperandRepresentation(i))) {
                    return true;
                }
            }
            return false;
        }
        // ARM64 / other ISAs: ADRP/ADR/ADD materialize addresses; LDR/LD1/LD1R load from memory
        String m = ins.getMnemonicString();
        String mUp = m != null ? m.toUpperCase(Locale.US) : "";
        if (mUp.equals("ADR") || mUp.equals("ADRP") || mUp.equals("ADD") || mUp.equals("LDR")
            || mUp.equals("LD1") || mUp.equals("LD1R") || mUp.equals("LDRB") || mUp.equals("LDRH")
            || mUp.equals("LDRSW") || mUp.equals("LDP")) {
            return true;
        }
        for (int i = 0; i < ins.getNumOperands(); i++) {
            if (isNonStackMemOperand(ins.getDefaultOperandRepresentation(i))) {
                return true;
            }
        }
        return false;
    }

    private static boolean isHalfSimdFloat(Set<String> mnems) {
        for (String m : mnems) {
            String base = (m.length() > 2 && m.startsWith("V")) ? m.substring(1) : m;
            if (base.equals("MOVHPS") || base.equals("MOVLPS")) return true;
        }
        return false;
    }

    private static boolean isHalfSimdDouble(Set<String> mnems) {
        for (String m : mnems) {
            String base = (m.length() > 2 && m.startsWith("V")) ? m.substring(1) : m;
            if (base.equals("MOVHPD") || base.equals("MOVLPD") || base.equals("MOVDDUP")) return true;
        }
        return false;
    }

    private static boolean isSimd16(Set<String> mnems, Set<String> op0s, String bnameLower) {
        if (bnameLower.contains("cst16")) return true;
        for (String m : mnems) {
            String base = (m.length() > 2 && m.startsWith("V")) ? m.substring(1) : m;
            if (base.equals("ANDPS") || base.equals("ANDPD") || base.equals("ANDNPS") || base.equals("ANDNPD")
                || base.equals("ORPS") || base.equals("ORPD") || base.equals("XORPS") || base.equals("XORPD")
                || base.equals("MOVAPS") || base.equals("MOVAPD") || base.equals("MOVUPS") || base.equals("MOVUPD")
                || base.equals("MOVDQA") || base.equals("MOVDQU") || base.equals("LDDQU")
                || base.equals("PSHUFB") || base.equals("PSHUFD") || base.equals("PSHUFW")
                || base.equals("PAND") || base.equals("PANDN") || base.equals("POR") || base.equals("PXOR")
                || base.equals("ADDPS") || base.equals("ADDPD") || base.equals("SUBPS") || base.equals("SUBPD")
                || base.equals("MULPS") || base.equals("MULPD") || base.equals("DIVPS") || base.equals("DIVPD")
                || base.equals("MINPS") || base.equals("MAXPS") || base.equals("MINPD") || base.equals("MAXPD")
                || base.equals("CMPPS") || base.equals("CMPPD") || base.equals("SHUFPS") || base.equals("SHUFPD")
                || base.equals("UNPCKLPS") || base.equals("UNPCKHPS") || base.equals("UNPCKLPD") || base.equals("UNPCKHPD")
                || base.equals("CVTDQ2PS") || base.equals("CVTPS2DQ") || base.equals("CVTDQ2PD")
                || base.startsWith("PADD") || base.startsWith("PSUB") || base.startsWith("PMUL")
                || base.startsWith("PCMP") || base.startsWith("PUNPCK") || base.startsWith("PACK")
                || base.startsWith("PBLEND") || base.startsWith("PMIN") || base.startsWith("PMAX")
                || base.startsWith("PAVG") || base.startsWith("PSAD") || base.startsWith("PMADD")
                || base.startsWith("BLENDP")
                || m.equals("LD1") || m.equals("LD1R")) {
                return true;
            }
        }
        if (mnems.contains("LDR")) {
            for (String op : op0s) {
                if (op.matches("q[0-9]+|v[0-9]+.*")) return true;
            }
        }
        return false;
    }

    private static boolean isScalarFloat(Set<String> mnems, Set<String> op0s, String bnameLower, String label) {
        if (bnameLower.contains("cst4")) return true;
        if (label.startsWith("FLOAT_") || label.startsWith("fRam") || label.startsWith("_fRam")) return true;
        for (String m : mnems) {
            String base = (m.length() > 2 && m.startsWith("V")) ? m.substring(1) : m;
            if ((base.endsWith("SS") && base.length() >= 4) || base.startsWith("CVTSS") || base.startsWith("CVTTSS")) {
                return true;
            }
        }
        if (mnems.contains("LDR")) {
            for (String op : op0s) {
                if (op.matches("s[0-9]+")) return true;
            }
        }
        return false;
    }

    private static boolean isScalarDouble(Set<String> mnems, Set<String> op0s, String bnameLower, String label) {
        if (bnameLower.contains("cst8")) return true;
        if (label.startsWith("DOUBLE_") || label.startsWith("dRam") || label.startsWith("_dRam")) return true;
        for (String m : mnems) {
            String base = (m.length() > 2 && m.startsWith("V")) ? m.substring(1) : m;
            if ((base.endsWith("SD") && base.length() >= 4) || base.startsWith("CVTSD") || base.startsWith("CVTTSD")) {
                return true;
            }
        }
        if (mnems.contains("LDR")) {
            for (String op : op0s) {
                if (op.matches("d[0-9]+")) return true;
            }
        }
        return false;
    }

    private static boolean isAddrLoad(Set<String> mnems) {
        return mnems.contains("LEA") || mnems.contains("ADR") || mnems.contains("ADRP") || mnems.contains("ADD");
    }

    private static boolean isDoubleSimd(Set<String> mnems) {
        for (String m : mnems) {
            String base = (m.length() > 2 && m.startsWith("V")) ? m.substring(1) : m;
            if (base.endsWith("PD") && !base.equals("ANDPD") && !base.equals("ANDNPD") && !base.equals("XORPD") && !base.equals("ORPD")) {
                return true;
            }
        }
        return false;
    }

    private static boolean isByteSimd(Set<String> mnems) {
        for (String m : mnems) {
            String base = (m.length() > 2 && m.startsWith("V")) ? m.substring(1) : m;
            if (base.equals("PSHUFB") || base.equals("PADDB") || base.equals("PSUBB")
                || base.equals("PCMPEQB") || base.equals("PCMPGTB") || base.equals("PAVGB")
                || base.equals("PSADBW") || base.equals("PBLENDVB") || base.equals("PMINUB")
                || base.equals("PMAXUB") || base.equals("PMINSB") || base.equals("PMAXSB")) {
                return true;
            }
        }
        return false;
    }

    private static String readPrintableCString(
        Memory mem,
        Address addr,
        long maxAvail,
        boolean allowEmpty,
        boolean strictSingleChar,
        ByteOrder order
    ) {
        int toRead = (int) Math.min(MAX_STR_LEN + 1, maxAvail);
        if (toRead < 1) return null;
        byte[] buf = new byte[toRead];
        try {
            mem.getBytes(addr, buf);
        } catch (Exception e) {
            return null;
        }
        if (buf[0] == 0) {
            return allowEmpty ? "" : null;
        }
        int nulIdx = -1;
        for (int i = 0; i < toRead; i++) {
            int b = buf[i] & 0xff;
            if (b == 0) {
                nulIdx = i;
                break;
            }
            boolean ok = (b >= 0x20 && b <= 0x7e) || b == 0x09 || b == 0x0a || b == 0x0d;
            if (!ok) {
                return null;
            }
        }
        if (nulIdx < 1 || nulIdx > MAX_STR_LEN) {
            return null;
        }
        // Distinguish 1-char string followed by alignment zero-padding (e.g. "E\0\0\0\0\0\0\0")
        // from an int32 array like {65, 66, 67} (where next int32 is a non-zero small int).
        if (strictSingleChar && nulIdx == 1 && toRead >= 8 && buf[1] == 0 && buf[2] == 0 && buf[3] == 0) {
            int nextI32 = ByteBuffer.wrap(buf, 4, 4).order(order).getInt();
            if (nextI32 != 0 && Math.abs(nextI32) <= 100000) {
                return null;
            }
        }
        return new String(buf, 0, nulIdx, StandardCharsets.US_ASCII);
    }

    private static String formatU32(int v) {
        if (v >= 0 && v <= 100000) {
            return Integer.toString(v);
        }
        return String.format(Locale.US, "0x%08x", v);
    }

    private static boolean isNormalFloat(float f) {
        if (!Float.isFinite(f)) return false;
        float af = Math.abs(f);
        return af == 0.0f || (af >= 1e-10f && af <= Float.MAX_VALUE);
    }

    private static boolean isNormalDouble(double d) {
        if (!Double.isFinite(d)) return false;
        double ad = Math.abs(d);
        return ad == 0.0 || (ad >= 1e-15 && ad <= Double.MAX_VALUE);
    }

    private static boolean allBytesEqual(byte[] buf) {
        if (buf.length == 0) return false;
        byte first = buf[0];
        for (int i = 1; i < buf.length; i++) {
            if (buf[i] != first) return false;
        }
        return true;
    }

    private String decodeSimd16(byte[] b16, ByteOrder order, Set<String> mnems) {
        ByteBuffer bb = ByteBuffer.wrap(b16).order(order);
        int[] u32 = new int[4];
        float[] f32 = new float[4];
        for (int i = 0; i < 4; i++) {
            u32[i] = bb.getInt(i * 4);
            f32[i] = Float.intBitsToFloat(u32[i]);
        }
        long[] u64 = new long[2];
        double[] f64 = new double[2];
        for (int i = 0; i < 2; i++) {
            u64[i] = bb.getLong(i * 8);
            f64[i] = Double.longBitsToDouble(u64[i]);
        }

        // Standard IEEE-754 sign/abs masks
        if (u64[0] == 0x7fffffffffffffffL && (u64[1] == 0L || u64[1] == 0x7fffffffffffffffL)) {
            return "fabs_mask (0x7fffffffffffffff)";
        }
        if (u64[0] == 0x8000000000000000L && (u64[1] == 0L || u64[1] == 0x8000000000000000L)) {
            return "negd_mask (0x8000000000000000)";
        }
        if (u32[0] == 0x7fffffff && (u32[1] == 0 || u32[1] == 0x7fffffff)) {
            return "fabsf_mask (0x7fffffff)";
        }
        if (u32[0] == 0x80000000 && (u32[1] == 0 || u32[1] == 0x80000000)) {
            return "negf_mask (0x80000000)";
        }

        // Uniform 16-byte splat constant (e.g. vectorized ASCII case-conversion mask 0x20 x16)
        if (allBytesEqual(b16) && b16[0] != 0) {
            return String.format(Locale.US, "u8[16]={0x%02x x16}", b16[0] & 0xff);
        }

        // Byte shuffle / byte mask heuristic
        boolean allSmallByteMask = true;
        boolean hasNonLane0Byte = false;
        for (int i = 0; i < 16; i++) {
            int bv = b16[i] & 0xff;
            if (bv > 0x1f && bv != 0x80 && bv != 0xff) {
                allSmallByteMask = false;
            }
            if ((i % 4 != 0) && bv != 0) {
                hasNonLane0Byte = true;
            }
        }
        if (isByteSimd(mnems) || (allSmallByteMask && hasNonLane0Byte)) {
            StringBuilder sb = new StringBuilder("u8[16]={");
            for (int i = 0; i < 16; i++) {
                if (i > 0) sb.append(", ");
                sb.append(String.format(Locale.US, "0x%02x", b16[i] & 0xff));
            }
            sb.append("}");
            return sb.toString();
        }

        if (isDoubleSimd(mnems)) {
            return String.format(
                Locale.US,
                "f64[2]={%s, %s} / u64[2]={0x%016x, 0x%016x}",
                Double.toString(f64[0]), Double.toString(f64[1]), u64[0], u64[1]
            );
        }

        StringBuilder uSb = new StringBuilder("u32[4]={");
        StringBuilder fSb = new StringBuilder("f32[4]={");
        for (int i = 0; i < 4; i++) {
            if (i > 0) {
                uSb.append(", ");
                fSb.append(", ");
            }
            uSb.append(formatU32(u32[i]));
            fSb.append(Float.toString(f32[i]));
        }
        uSb.append("} / ").append(fSb).append("}");
        return uSb.toString();
    }

    private String tryDecodePointerStringTable(
        Memory mem,
        Address to,
        long boundedLen,
        ByteOrder order,
        int maxPtrCap
    ) {
        int ptrSize = currentProgram.getDefaultPointerSize();
        if (ptrSize != 4 && ptrSize != 8) return null;
        int maxPtrs = (int) Math.min(maxPtrCap, Math.max(1L, boundedLen / ptrSize));
        if (maxPtrs < 1) return null;
        AddressSpace space = currentProgram.getAddressFactory().getDefaultAddressSpace();
        List<String> strs = new ArrayList<>();
        byte[] buf = new byte[ptrSize];
        for (int i = 0; i < maxPtrs; i++) {
            try {
                mem.getBytes(to.add((long) i * ptrSize), buf);
            } catch (Exception e) {
                break;
            }
            ByteBuffer bb = ByteBuffer.wrap(buf).order(order);
            long ptrVal = (ptrSize == 8) ? bb.getLong() : (bb.getInt() & 0xffffffffL);
            if (ptrVal == 0L) break;
            Address target;
            try {
                target = space.getAddress(ptrVal);
            } catch (Exception e) {
                break;
            }
            MemoryBlock tblk = mem.getBlock(target);
            if (tblk == null || !tblk.isInitialized() || tblk.isWrite() || tblk.isExecute()) {
                break;
            }
            long tavail = tblk.getEnd().subtract(target) + 1;
            String s = readPrintableCString(mem, target, tavail, true, false, order);
            if (s == null) break;
            strs.add(quoteDisplayString(s));
        }
        if (strs.isEmpty()) return null;
        if (maxPtrCap == 1 && strs.size() == 1) {
            return strs.get(0);
        }
        StringBuilder sb = new StringBuilder();
        sb.append("str_table[").append(strs.size()).append("]={");
        for (int i = 0; i < strs.size(); i++) {
            if (i > 0) sb.append(", ");
            sb.append(strs.get(i));
        }
        sb.append("}");
        return sb.toString();
    }

    private String decodeRodataEntry(
        Address to,
        String label,
        Memory mem,
        MemoryBlock blk,
        Set<String> mnems,
        Set<String> op0s,
        Set<String> funcAllMnems,
        TreeSet<Address> allCandidateAddrs,
        SymbolTable symTab
    ) {
        ByteOrder order = mem.isBigEndian() ? ByteOrder.BIG_ENDIAN : ByteOrder.LITTLE_ENDIAN;
        String bname = blk.getName() != null ? blk.getName() : "";
        String bnameLower = bname.toLowerCase(Locale.US);
        boolean isRelRo = bname.equals(".data.rel.ro") || bname.startsWith(".data.rel.ro.");
        long maxAvail = blk.getEnd().subtract(to) + 1;
        if (maxAvail <= 0) return null;

        // Compute upper bound to next symbol or next referenced address inside same block
        long boundedLen = maxAvail;
        try {
            SymbolIterator sit = symTab.getPrimarySymbolIterator(to.next(), true);
            if (sit.hasNext()) {
                Symbol nsym = sit.next();
                if (nsym != null && blk.contains(nsym.getAddress())) {
                    long dist = nsym.getAddress().subtract(to);
                    if (dist > 0 && dist < boundedLen) {
                        boundedLen = dist;
                    }
                }
            }
        } catch (Exception ignored) {
        }
        Address higherCand = allCandidateAddrs.higher(to);
        if (higherCand != null && blk.contains(higherCand)) {
            long dist = higherCand.subtract(to);
            if (dist > 0 && dist < boundedLen) {
                boundedLen = dist;
            }
        }

        // 0. RELRO pointer tables (e.g. static const char * const table[])
        if (isRelRo || label.startsWith("PTR_")) {
            int maxPtrCap;
            if (isAddrLoad(mnems)) {
                maxPtrCap = 16;
            } else if (isSimd16(mnems, op0s, bnameLower)) {
                maxPtrCap = Math.max(1, 16 / Math.max(4, currentProgram.getDefaultPointerSize()));
            } else {
                maxPtrCap = 1;
            }
            String tbl = tryDecodePointerStringTable(mem, to, boundedLen, order, maxPtrCap);
            if (tbl != null) return tbl;
            if (isRelRo) return null;
        }

        // 1. Defined Ghidra string or explicit string reference
        Data d = currentProgram.getListing().getDefinedDataAt(to);
        if (d != null && d.hasStringValue()) {
            Object val = d.getValue();
            if (val != null) {
                return quoteDisplayString(val.toString());
            }
        }

        boolean halfSimdF = isHalfSimdFloat(mnems);
        boolean halfSimdD = isHalfSimdDouble(mnems);
        boolean simd16 = isSimd16(mnems, op0s, bnameLower);
        boolean scalarF = isScalarFloat(mnems, op0s, bnameLower, label);
        boolean scalarD = isScalarDouble(mnems, op0s, bnameLower, label);
        boolean funcHasXor = funcAllMnems.contains("XORPS") || funcAllMnems.contains("XORPD")
            || funcAllMnems.contains("PXOR") || funcAllMnems.contains("VXORPS")
            || funcAllMnems.contains("VXORPD") || funcAllMnems.contains("VPXOR");

        if (!simd16 && !scalarF && !scalarD && !halfSimdF && !halfSimdD
            && (label.startsWith("s_") || bnameLower.contains("str") || isAddrLoad(mnems))) {
            boolean allowEmpty = label.startsWith("s_") || isAddrLoad(mnems);
            boolean strictSingle = !(label.startsWith("s_") || bnameLower.contains("str"));
            String sval = readPrintableCString(mem, to, maxAvail, allowEmpty, strictSingle, order);
            if (sval != null) {
                return quoteDisplayString(sval);
            }
        }

        // 2a. 8-byte half-XMM loads (MOVHPS/MOVLPS = 2x float; MOVHPD/MOVLPD/MOVDDUP = double)
        if (halfSimdF && maxAvail >= 8) {
            byte[] b8 = new byte[8];
            try {
                mem.getBytes(to, b8);
                ByteBuffer bb = ByteBuffer.wrap(b8).order(order);
                int i0 = bb.getInt(0);
                int i1 = bb.getInt(4);
                return String.format(
                    Locale.US,
                    "f32[2]={%s, %s} (0x%08x, 0x%08x)",
                    Float.toString(Float.intBitsToFloat(i0)),
                    Float.toString(Float.intBitsToFloat(i1)),
                    i0, i1
                );
            } catch (Exception ignored) {
            }
        }
        if (halfSimdD && maxAvail >= 8) {
            byte[] b8 = new byte[8];
            try {
                mem.getBytes(to, b8);
                long bits = ByteBuffer.wrap(b8).order(order).getLong();
                return String.format(Locale.US, "double=%s (0x%016x)", Double.toString(Double.longBitsToDouble(bits)), bits);
            } catch (Exception ignored) {
            }
        }

        // 2b. 16-byte SSE/AVX/NEON SIMD vector or mask
        if (simd16 && maxAvail >= 16) {
            byte[] b16 = new byte[16];
            try {
                mem.getBytes(to, b16);
                return decodeSimd16(b16, order, mnems);
            } catch (Exception ignored) {
            }
        }

        // 3. Scalar float (4B) — also recognizes -O0 movss + andps fabsf/negf masks!
        if (scalarF && maxAvail >= 4) {
            byte[] b4 = new byte[4];
            try {
                mem.getBytes(to, b4);
                int bits = ByteBuffer.wrap(b4).order(order).getInt();
                if (bits == 0x7fffffff) {
                    return "fabsf_mask (0x7fffffff)";
                }
                if (bits == 0x80000000) {
                    return funcHasXor ? "negf_mask (0x80000000)" : "float=-0.0 / negf_mask (0x80000000)";
                }
                float fv = Float.intBitsToFloat(bits);
                return String.format(Locale.US, "float=%s (0x%08x)", Float.toString(fv), bits);
            } catch (Exception ignored) {
            }
        }

        // 4. Scalar double (8B) — also recognizes -O0 movsd + andpd fabs/negd masks!
        if (scalarD && maxAvail >= 8) {
            byte[] b8 = new byte[8];
            try {
                mem.getBytes(to, b8);
                long bits = ByteBuffer.wrap(b8).order(order).getLong();
                if (bits == 0x7fffffffffffffffL) {
                    return "fabs_mask (0x7fffffffffffffff)";
                }
                if (bits == 0x8000000000000000L) {
                    return funcHasXor ? "negd_mask (0x8000000000000000)" : "double=-0.0 / negd_mask (0x8000000000000000)";
                }
                double dv = Double.longBitsToDouble(bits);
                return String.format(Locale.US, "double=%s (0x%016x)", Double.toString(dv), bits);
            } catch (Exception ignored) {
            }
        }

        // 4b. Defined float/double DataType in Ghidra listing
        if (d != null && d.getDataType() != null) {
            String dtName = d.getDataType().getName().toLowerCase(Locale.US);
            if (dtName.equals("float") && maxAvail >= 4) {
                try {
                    byte[] b4 = new byte[4];
                    mem.getBytes(to, b4);
                    int bits = ByteBuffer.wrap(b4).order(order).getInt();
                    if (bits == 0x7fffffff) return "fabsf_mask (0x7fffffff)";
                    if (bits == 0x80000000) return "negf_mask (0x80000000)";
                    return String.format(Locale.US, "float=%s (0x%08x)", Float.toString(Float.intBitsToFloat(bits)), bits);
                } catch (Exception ignored) {
                }
            } else if (dtName.equals("double") && maxAvail >= 8) {
                try {
                    byte[] b8 = new byte[8];
                    mem.getBytes(to, b8);
                    long bits = ByteBuffer.wrap(b8).order(order).getLong();
                    if (bits == 0x7fffffffffffffffL) return "fabs_mask (0x7fffffffffffffff)";
                    if (bits == 0x8000000000000000L) return "negd_mask (0x8000000000000000)";
                    return String.format(Locale.US, "double=%s (0x%016x)", Double.toString(Double.longBitsToDouble(bits)), bits);
                } catch (Exception ignored) {
                }
            }
        }

        // 4c. MOVQ / MOVD or pseudoC-only IEEE-754 mask / 8B SIMD splat check
        if (maxAvail >= 8) {
            try {
                byte[] b8 = new byte[8];
                mem.getBytes(to, b8);
                long bits64 = ByteBuffer.wrap(b8).order(order).getLong();
                if (bits64 == 0x7fffffffffffffffL) {
                    return "fabs_mask (0x7fffffffffffffff)";
                }
                if (bits64 == 0x8000000000000000L) {
                    return "negd_mask (0x8000000000000000)";
                }
                int lo32 = ByteBuffer.wrap(b8).order(order).getInt(0);
                int hi32 = ByteBuffer.wrap(b8).order(order).getInt(4);
                if (lo32 == 0x7fffffff && (hi32 == 0 || hi32 == 0x7fffffff)) {
                    return "fabsf_mask (0x7fffffff)";
                }
                if (lo32 == 0x80000000 && (hi32 == 0 || hi32 == 0x80000000)) {
                    return "negf_mask (0x80000000)";
                }
                if (mnems.contains("MOVQ") || mnems.contains("VMOVQ")) {
                    if (allBytesEqual(b8) && b8[0] != 0) {
                        return String.format(Locale.US, "u8[8]={0x%02x x8} (u64=0x%016x)", b8[0] & 0xff, bits64);
                    }
                    if (lo32 == hi32 && Math.abs(lo32) > 100000) {
                        float f0 = Float.intBitsToFloat(lo32);
                        if (isNormalFloat(f0) && f0 != 0.0f) {
                            return String.format(Locale.US, "f32[2]={%s, %s} (0x%08x)", Float.toString(f0), Float.toString(f0), lo32);
                        }
                    }
                    double dv = Double.longBitsToDouble(bits64);
                    if (isNormalDouble(dv) && dv != 0.0) {
                        return String.format(Locale.US, "double=%s (0x%016x)", Double.toString(dv), bits64);
                    }
                    return String.format(Locale.US, "u64=0x%016x (%d)", bits64, bits64);
                }
            } catch (Exception ignored) {
            }
        }

        // 5. Fallback: printable C-string check, then small LUT / scalar / raw bytes (up to 32B)
        String fallbackStr = readPrintableCString(mem, to, maxAvail, false, true, order);
        if (fallbackStr != null && fallbackStr.length() >= 1) {
            return quoteDisplayString(fallbackStr);
        }

        int readLen = (int) Math.min(32, boundedLen);
        if (readLen <= 0) return null;
        byte[] raw = new byte[readLen];
        try {
            mem.getBytes(to, raw);
        } catch (Exception e) {
            return null;
        }
        ByteBuffer bb = ByteBuffer.wrap(raw).order(order);

        if (readLen == 4) {
            int iv = bb.getInt(0);
            if (iv == 0x7fffffff) return "fabsf_mask (0x7fffffff)";
            if (iv == 0x80000000) return "negf_mask (0x80000000)";
            float fv = Float.intBitsToFloat(iv);
            if (Math.abs(iv) > 100000 && isNormalFloat(fv) && fv != 0.0f) {
                return String.format(Locale.US, "float=%s (0x%08x)", Float.toString(fv), iv);
            }
            return String.format(Locale.US, "i32[1]={%d} (0x%08x)", iv, iv);
        }

        if (readLen == 8) {
            if (allBytesEqual(raw) && raw[0] != 0) {
                return String.format(Locale.US, "u8[8]={0x%02x x8} (u64=0x%016x)", raw[0] & 0xff, bb.getLong(0));
            }
            long lv = bb.getLong(0);
            double dv = Double.longBitsToDouble(lv);
            int i0 = bb.getInt(0);
            int i1 = bb.getInt(4);
            boolean bothSmallInts = (Math.abs(i0) <= 100000 && Math.abs(i1) <= 100000);
            if (!bothSmallInts && isNormalDouble(dv) && dv != 0.0) {
                return String.format(Locale.US, "double=%s (0x%016x)", Double.toString(dv), lv);
            }
            float f0 = Float.intBitsToFloat(i0);
            if (!bothSmallInts && i1 == 0 && Math.abs(i0) > 100000 && isNormalFloat(f0) && f0 != 0.0f) {
                return String.format(Locale.US, "float=%s (0x%08x)", Float.toString(f0), i0);
            }
        }

        if (readLen >= 4 && (readLen % 4 == 0)) {
            int k = readLen / 4;
            int[] ints = new int[k];
            float[] flts = new float[k];
            int nSmallInt = 0;
            int nNormFlt = 0;
            int nNonZeroFlt = 0;
            for (int i = 0; i < k; i++) {
                ints[i] = bb.getInt(i * 4);
                flts[i] = Float.intBitsToFloat(ints[i]);
                if (Math.abs(ints[i]) <= 10000000) nSmallInt++;
                if (isNormalFloat(flts[i])) {
                    nNormFlt++;
                    if (flts[i] != 0.0f) nNonZeroFlt++;
                }
            }
            if (nNormFlt == k && nNonZeroFlt > 0 && nSmallInt < k) {
                StringBuilder sb = new StringBuilder("f32[").append(k).append("]={");
                for (int i = 0; i < k; i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(Float.toString(flts[i]));
                }
                sb.append("}");
                return sb.toString();
            }
            if (readLen % 8 == 0 && nSmallInt < k) {
                int k2 = readLen / 8;
                double[] dbls = new double[k2];
                int nNormDbl = 0;
                int nNonZeroDbl = 0;
                for (int i = 0; i < k2; i++) {
                    dbls[i] = Double.longBitsToDouble(bb.getLong(i * 8));
                    if (isNormalDouble(dbls[i])) {
                        nNormDbl++;
                        if (dbls[i] != 0.0) nNonZeroDbl++;
                    }
                }
                if (nNormDbl == k2 && nNonZeroDbl > 0) {
                    StringBuilder sb = new StringBuilder("f64[").append(k2).append("]={");
                    for (int i = 0; i < k2; i++) {
                        if (i > 0) sb.append(", ");
                        sb.append(Double.toString(dbls[i]));
                    }
                    sb.append("}");
                    return sb.toString();
                }
            }
            if (nSmallInt * 2 >= k) {
                StringBuilder sb = new StringBuilder("i32[").append(k).append("]={");
                for (int i = 0; i < k; i++) {
                    if (i > 0) sb.append(", ");
                    sb.append(ints[i]);
                }
                sb.append("}");
                return sb.toString();
            }
        }

        StringBuilder sb = new StringBuilder("bytes[").append(readLen).append("]={");
        for (int i = 0; i < readLen; i++) {
            if (i > 0) sb.append(", ");
            sb.append(String.format(Locale.US, "0x%02x", raw[i] & 0xff));
        }
        sb.append("}");
        return sb.toString();
    }

    @Override
    protected void run() throws Exception {
        String[] args = getScriptArgs();
        if (args.length < 1) {
            throw new IllegalArgumentException("Usage: GhidraExport.java <output_jsonl> [name_prefix]");
        }
        String outPath = args[0];
        String namePrefix = args.length >= 2 ? args[1] : "target_";

        DecompInterface ifc = new DecompInterface();
        DecompileOptions opts = new DecompileOptions();
        ifc.setOptions(opts);
        ifc.toggleCCode(true);
        ifc.toggleSyntaxTree(true);
        ifc.setSimplificationStyle("decompile");
        if (!ifc.openProgram(currentProgram)) {
            throw new RuntimeException("Failed to open program in DecompInterface");
        }

        String archName = currentProgram.getLanguage().getProcessor().toString();
        boolean isX86 = archName.toLowerCase(Locale.US).contains("x86");
        Memory mem = currentProgram.getMemory();
        SymbolTable symTab = currentProgram.getSymbolTable();
        AddressSpace defSpace = currentProgram.getAddressFactory().getDefaultAddressSpace();

        int exported = 0;
        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outPath))) {
            FunctionIterator fiter = currentProgram.getFunctionManager().getFunctions(true);
            while (fiter.hasNext() && !monitor.isCancelled()) {
                Function fn = fiter.next();
                String fname = fn.getName();
                if (!namePrefix.isEmpty() && !fname.startsWith(namePrefix)) {
                    continue;
                }
                DecompileResults res = ifc.decompileFunction(fn, 30, monitor);
                if (res == null || !res.decompileCompleted() || res.getDecompiledFunction() == null) {
                    continue;
                }
                String pseudoC = res.getDecompiledFunction().getC();
                if (pseudoC == null || pseudoC.trim().isEmpty()) {
                    continue;
                }

                // 1. Export ABI param_regs strictly from stripped binary HighFunction storage
                List<String> paramRegs = new ArrayList<>();
                HighFunction hf = res.getHighFunction();
                if (hf != null) {
                    LocalSymbolMap lsm = hf.getLocalSymbolMap();
                    if (lsm != null) {
                        int numParams = lsm.getNumParams();
                        for (int i = 0; i < numParams; i++) {
                            HighSymbol ps = lsm.getParamSymbol(i);
                            if (ps == null) continue;
                            String pname = ps.getName();
                            DataType pdt = ps.getDataType();
                            String dt = pdt != null ? pdt.getDisplayName() : "unknown";
                            String storage = ps.getStorage() != null ? ps.getStorage().toString() : "unknown";
                            paramRegs.add(pname + " (" + dt + ") @ " + storage);
                        }
                    }
                }

                // 2. Walk instructions once: collect compact stripped asm AND direct memory references
                StringBuilder asmBuf = new StringBuilder();
                int asmCount = 0;
                boolean asmTruncated = false;
                Map<Address, Set<String>> addrMnemonics = new LinkedHashMap<>();
                Map<Address, Set<String>> addrOp0s = new LinkedHashMap<>();
                Set<String> funcAllMnems = new LinkedHashSet<>();

                InstructionIterator iit = currentProgram.getListing().getInstructions(fn.getBody(), true);
                while (iit.hasNext()) {
                    Instruction ins = iit.next();
                    String mnem = ins.getMnemonicString();
                    String mnemUp = mnem != null ? mnem.toUpperCase(Locale.US) : "";
                    funcAllMnems.add(mnemUp);
                    String op0 = ins.getNumOperands() > 0 ? ins.getDefaultOperandRepresentation(0) : "";

                    if (!asmTruncated) {
                        if (asmCount < MAX_ASM_INSNS) {
                            StringBuilder lineSb = new StringBuilder();
                            lineSb.append(ins.getAddress().toString()).append(": ").append(mnem);
                            int nops = ins.getNumOperands();
                            if (nops > 0) {
                                lineSb.append(' ');
                                for (int oi = 0; oi < nops; oi++) {
                                    if (oi > 0) lineSb.append(", ");
                                    lineSb.append(ins.getDefaultOperandRepresentation(oi));
                                }
                            }
                            lineSb.append('\n');
                            if (asmBuf.length() + lineSb.length() <= MAX_ASM_CHARS) {
                                asmBuf.append(lineSb);
                                asmCount++;
                            } else {
                                asmTruncated = true;
                            }
                        } else {
                            asmTruncated = true;
                        }
                    }

                    for (Reference ref : ins.getReferencesFrom()) {
                        Address to = ref.getToAddress();
                        if (to == null || !to.isMemoryAddress()) continue;
                        if (!isDirectDataRef(ins, ref, isX86)) continue;
                        addrMnemonics.computeIfAbsent(to, k -> new LinkedHashSet<>()).add(mnemUp);
                        if (op0 != null && !op0.isEmpty()) {
                            addrOp0s.computeIfAbsent(to, k -> new LinkedHashSet<>()).add(op0.toLowerCase(Locale.US));
                        }
                    }
                }

                // 3. Scan pseudoC for explicit data labels (DAT_*, _DAT_*, [ufd]Ram*, FLOAT_*, DOUBLE_*, PTR_*, s_*)
                Map<String, Address> pseudoLabelToAddr = new LinkedHashMap<>();
                Set<Address> pseudoAddrs = new LinkedHashSet<>();
                Matcher m = PSEUDO_REF_PAT.matcher(pseudoC);
                while (m.find()) {
                    String fullIdent = m.group(1);
                    String hexAddr = m.group(2);
                    if (pseudoLabelToAddr.containsKey(fullIdent)) continue;
                    try {
                        Address addr = defSpace.getAddress(hexAddr);
                        if (addr != null && mem.contains(addr)) {
                            pseudoLabelToAddr.put(fullIdent, addr);
                            pseudoAddrs.add(addr);
                        }
                    } catch (Exception ignored) {
                    }
                }

                // Collect all valid candidate addresses (for next-address bounding)
                TreeSet<Address> allCandidateAddrs = new TreeSet<>();
                for (Address a : pseudoAddrs) {
                    MemoryBlock blk = mem.getBlock(a);
                    if (!isSkippedBlock(blk)) allCandidateAddrs.add(a);
                }
                for (Address a : addrMnemonics.keySet()) {
                    MemoryBlock blk = mem.getBlock(a);
                    if (!isSkippedBlock(blk)) allCandidateAddrs.add(a);
                }

                // 4. Decode .rodata constants (prioritize explicit pseudoC labels first, then remaining insn refs)
                Map<String, String> rodata = new LinkedHashMap<>();
                for (Map.Entry<String, Address> pe : pseudoLabelToAddr.entrySet()) {
                    if (rodata.size() >= MAX_RODATA_ENTRIES) break;
                    String label = pe.getKey();
                    Address to = pe.getValue();
                    MemoryBlock blk = mem.getBlock(to);
                    if (isSkippedBlock(blk)) continue;
                    Set<String> mnems = addrMnemonics.getOrDefault(to, Collections.emptySet());
                    Set<String> op0s = addrOp0s.getOrDefault(to, Collections.emptySet());
                    String decoded = decodeRodataEntry(
                        to, label, mem, blk, mnems, op0s, funcAllMnems, allCandidateAddrs, symTab
                    );
                    if (decoded != null && !decoded.isEmpty()) {
                        rodata.put(label, decoded);
                    }
                }

                for (Map.Entry<Address, Set<String>> ie : addrMnemonics.entrySet()) {
                    if (rodata.size() >= MAX_RODATA_ENTRIES) break;
                    Address to = ie.getKey();
                    if (pseudoAddrs.contains(to)) continue;
                    MemoryBlock blk = mem.getBlock(to);
                    if (isSkippedBlock(blk)) continue;
                    Symbol sym = symTab.getPrimarySymbol(to);
                    String label = (sym != null && sym.getName() != null && !sym.getName().isEmpty())
                        ? sym.getName()
                        : ("DAT_" + to.toString());
                    if (rodata.containsKey(label)) continue;
                    Set<String> mnems = ie.getValue();
                    Set<String> op0s = addrOp0s.getOrDefault(to, Collections.emptySet());
                    String decoded = decodeRodataEntry(
                        to, label, mem, blk, mnems, op0s, funcAllMnems, allCandidateAddrs, symTab
                    );
                    if (decoded != null && !decoded.isEmpty()) {
                        rodata.put(label, decoded);
                    }
                }

                // 5. Harvest stack-frame layout (offset, size, type, name) for contiguous aggregate recovery
                List<String> stackEntries = new ArrayList<>();
                StackFrame sf = fn.getStackFrame();
                if (sf != null) {
                    Variable[] svars = sf.getStackVariables();
                    if (svars != null) {
                        for (Variable v : svars) {
                            if (stackEntries.size() >= MAX_STACK_ENTRIES) break;
                            int off = v.getStackOffset();
                            int len = v.getLength();
                            String dt = v.getDataType() != null ? v.getDataType().getDisplayName() : "unknown";
                            String vn = v.getName();
                            String offHex = off < 0
                                ? String.format(Locale.US, "-0x%x", -off)
                                : String.format(Locale.US, "+0x%x", off);
                            stackEntries.add(String.format(Locale.US, "%s (%dB) %s %s", offHex, len, dt, vn));
                        }
                    }
                }

                StringBuilder roJson = new StringBuilder("{");
                boolean first = true;
                for (Map.Entry<String, String> e : rodata.entrySet()) {
                    if (!first) roJson.append(",");
                    first = false;
                    roJson.append("\"").append(jsonEscape(e.getKey())).append("\":\"")
                          .append(jsonEscape(e.getValue())).append("\"");
                }
                roJson.append("}");

                StringBuilder prJson = new StringBuilder("[");
                for (int i = 0; i < paramRegs.size(); i++) {
                    if (i > 0) prJson.append(",");
                    prJson.append("\"").append(jsonEscape(paramRegs.get(i))).append("\"");
                }
                prJson.append("]");

                StringBuilder stJson = new StringBuilder("[");
                for (int i = 0; i < stackEntries.size(); i++) {
                    if (i > 0) stJson.append(",");
                    stJson.append("\"").append(jsonEscape(stackEntries.get(i))).append("\"");
                }
                stJson.append("]");

                String line = String.format(
                    Locale.US,
                    "{\"func_name\":\"%s\",\"entry\":\"%s\",\"arch\":\"%s\",\"ghidra_pseudo\":\"%s\",\"rodata\":%s,\"param_regs\":%s,\"stack_layout\":%s,\"asm\":\"%s\"}\n",
                    jsonEscape(fname),
                    jsonEscape(fn.getEntryPoint().toString()),
                    jsonEscape(archName),
                    jsonEscape(pseudoC),
                    roJson.toString(),
                    prJson.toString(),
                    stJson.toString(),
                    jsonEscape(asmBuf.toString())
                );
                bw.write(line);
                exported++;
            }
        } finally {
            ifc.dispose();
        }
        println("GhidraExport: exported " + exported + " functions to " + outPath);
    }
}
