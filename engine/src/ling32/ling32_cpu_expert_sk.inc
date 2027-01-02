// src/ling32/ling32_cpu_expert_sk.inc - the S_K superblock helpers of the CPU expert kernels (included INSIDE an anonymous namespace by ling32_cpu_expert.cpp and
// ling32_cpu_expert_avx2.cpp).
//
// Why an .inc inside an anonymous namespace and not inline functions in a header: the two including files are compiled with different instruction sets (the AVX2 one with
// /arch:AVX2 or -mavx2 -mfma -mf16c, the baseline one without), so an `inline` helper would be one ODR entity with two bodies, and the linker may keep the AVX2-encoded copy for the
// baseline caller too: the scalar fallback would then execute VEX instructions on exactly the CPU it exists for.  Internal linkage gives every file its own copy.

float half_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) bits = sign;
        else {   // subnormal
            exp = 1;
            while (!(man & 0x400u)) { man <<= 1; --exp; }
            man &= 0x3FFu;
            bits = sign | ((exp + 112u) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// the 256 weights of one superblock payload as floats q[lane * 8 + j] -> qT[j * 32 + lane]
template <int CODE>
inline void unpack_q(const uint8_t* pl, float* qT) {
    constexpr float kHalf = CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : CODE == 6 ? 31.5f : 0.0f;
    for (int idx = 0; idx < 256; ++idx) {
        const int lane = idx >> 3, j = idx & 7;
        float q;
        if (CODE == 8) {
            q = static_cast<float>(static_cast<int8_t>(pl[idx]));
        } else {
            const uint32_t byte = pl[idx >> 1];
            uint32_t v = (idx & 1) ? (byte >> 4) : (byte & 0xFu);
            if (CODE == 5) v |= ((pl[128 + (idx >> 3)] >> (idx & 7)) & 1u) << 4;
            else if (CODE == 6) v |= ((pl[128 + (idx >> 2)] >> (2 * (idx & 3))) & 3u) << 4;
            q = static_cast<float>(v) - kHalf;
        }
        qT[j * 32 + lane] = q;
    }
}
