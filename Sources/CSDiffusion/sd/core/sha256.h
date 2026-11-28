// Build 11 (PersonaSpike diagnostics): tiny self-contained SHA-256
// (FIPS 180-4) used ONLY to fingerprint prompt strings across the
// Swift -> wrapper -> DGL -> tokenizer layers, so a device run log can
// prove every layer saw the same bytes. Header-only, no state shared
// between callers, not used for anything security-sensitive.
#ifndef __SD_CORE_SHA256_H__
#define __SD_CORE_SHA256_H__

#include <cstdint>
#include <cstring>
#include <string>

namespace sd::diag {

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        state_[0] = 0x6a09e667; state_[1] = 0xbb67ae85; state_[2] = 0x3c6ef372; state_[3] = 0xa54ff53a;
        state_[4] = 0x510e527f; state_[5] = 0x9b05688c; state_[6] = 0x1f83d9ab; state_[7] = 0x5be0cd19;
        bitlen_   = 0;
        datalen_  = 0;
    }

    void update(const uint8_t* data, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            buffer_[datalen_] = data[i];
            datalen_++;
            if (datalen_ == 64) {
                transform();
                bitlen_ += 512;
                datalen_ = 0;
            }
        }
    }

    void final(uint8_t hash[32]) {
        uint32_t i = datalen_;
        buffer_[i++] = 0x80;
        if (datalen_ < 56) {
            while (i < 56) buffer_[i++] = 0x00;
        } else {
            while (i < 64) buffer_[i++] = 0x00;
            transform();
            std::memset(buffer_, 0, 56);
        }
        bitlen_ += static_cast<uint64_t>(datalen_) * 8;
        buffer_[63] = static_cast<uint8_t>(bitlen_);
        buffer_[62] = static_cast<uint8_t>(bitlen_ >> 8);
        buffer_[61] = static_cast<uint8_t>(bitlen_ >> 16);
        buffer_[60] = static_cast<uint8_t>(bitlen_ >> 24);
        buffer_[59] = static_cast<uint8_t>(bitlen_ >> 32);
        buffer_[58] = static_cast<uint8_t>(bitlen_ >> 40);
        buffer_[57] = static_cast<uint8_t>(bitlen_ >> 48);
        buffer_[56] = static_cast<uint8_t>(bitlen_ >> 56);
        transform();
        for (i = 0; i < 4; ++i) {
            for (uint32_t j = 0; j < 8; ++j) {
                hash[i + (j * 4)] = static_cast<uint8_t>((state_[j] >> (24 - i * 8)) & 0x000000ff);
            }
        }
    }

private:
    static uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void transform() {
        static const uint32_t k[64] = {
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
            0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
            0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
            0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
            0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
            0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
            0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
        uint32_t m[64];
        for (uint32_t i = 0, j = 0; i < 16; ++i, j += 4) {
            m[i] = (static_cast<uint32_t>(buffer_[j]) << 24) | (static_cast<uint32_t>(buffer_[j + 1]) << 16) |
                   (static_cast<uint32_t>(buffer_[j + 2]) << 8) | (static_cast<uint32_t>(buffer_[j + 3]));
        }
        for (uint32_t i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            const uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i]                = m[i - 16] + s0 + m[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (uint32_t i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = h + s1 + ch + k[i] + m[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t mj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + mj;
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
        state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
    }

    uint8_t buffer_[64] = {};
    uint8_t datalen_    = 0;
    uint64_t bitlen_    = 0;
    uint32_t state_[8]  = {};
};

inline std::string sha256_hex(const void* data, size_t len) {
    Sha256 ctx;
    ctx.update(static_cast<const uint8_t*>(data), len);
    uint8_t digest[32];
    ctx.final(digest);
    static const char* hexd = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t byte : digest) {
        out += hexd[byte >> 4];
        out += hexd[byte & 0x0f];
    }
    return out;
}

inline std::string sha256_hex(const std::string& s) {
    return sha256_hex(s.data(), s.size());
}

}  // namespace sd::diag

#endif  // __SD_CORE_SHA256_H__
