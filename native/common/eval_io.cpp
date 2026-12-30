#include "eval_io.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <sys/stat.h>

namespace eval_native {

namespace {

constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

uint32_t compute_crc32(const uint8_t * data, size_t len) {
    static uint32_t table[256];
    static bool     inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
            table[i] = c;
        }
        inited = true;
    }
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) crc = table[(crc ^ data[i]) & 0xFFu] ^ (crc >> 8u);
    return crc ^ 0xFFFFFFFFu;
}

void write_u16_le(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8u) & 0xFFu));
}

void write_u32_le(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

void write_u64_le(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}

std::vector<uint32_t> utf8_to_utf32(const std::string & s) {
    std::vector<uint32_t> out;
    size_t i = 0;
    while (i < s.size()) {
        uint8_t c = static_cast<uint8_t>(s[i]);
        uint32_t cp = 0;
        if (c < 0x80u) { cp = c; i += 1; }
        else if ((c & 0xE0u) == 0xC0u && i + 1 < s.size()) {
            cp = ((c & 0x1Fu) << 6) | (static_cast<uint8_t>(s[i + 1]) & 0x3Fu); i += 2;
        } else if ((c & 0xF0u) == 0xE0u && i + 2 < s.size()) {
            cp = ((c & 0x0Fu) << 12) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 2]) & 0x3Fu); i += 3;
        } else if ((c & 0xF8u) == 0xF0u && i + 3 < s.size()) {
            cp = ((c & 0x07u) << 18) | ((static_cast<uint8_t>(s[i + 1]) & 0x3Fu) << 12) |
                 ((static_cast<uint8_t>(s[i + 2]) & 0x3Fu) << 6) | (static_cast<uint8_t>(s[i + 3]) & 0x3Fu); i += 4;
        } else { cp = 0xFFFDu; i += 1; }
        out.push_back(cp);
    }
    return out;
}

void append_utf8(std::string & out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

class JsonParser {
public:
    explicit JsonParser(const std::string & s) : s_(s) {}
    bool parse(JsonVal & out, std::string & err) {
        skip_ws();
        if (!parse_val(out, err)) return false;
        skip_ws();
        if (pos_ != s_.size()) { err = "trailing characters"; return false; }
        return true;
    }

private:
    void skip_ws() {
        while (pos_ < s_.size() && (s_[pos_] == ' ' || s_[pos_] == '\t' || s_[pos_] == '\n' || s_[pos_] == '\r')) ++pos_;
    }
    bool parse_hex4(uint32_t & out) {
        if (pos_ + 4 > s_.size()) return false;
        out = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[pos_++];
            out <<= 4;
            if (c >= '0' && c <= '9') out |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') out |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') out |= static_cast<uint32_t>(c - 'A' + 10);
            else return false;
        }
        return true;
    }
    bool parse_string(std::string & out, std::string & err) {
        if (pos_ >= s_.size() || s_[pos_] != '"') { err = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < s_.size()) {
            char c = s_[pos_++];
            if (c == '"') return true;
            if (c == '\\') {
                if (pos_ >= s_.size()) { err = "unterminated escape"; return false; }
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(cp)) { err = "bad \\u escape"; return false; }
                        if (cp >= 0xD800u && cp <= 0xDBFFu && pos_ + 2 <= s_.size() && s_[pos_] == '\\' && s_[pos_ + 1] == 'u') {
                            pos_ += 2;
                            uint32_t lo = 0;
                            if (!parse_hex4(lo)) { err = "bad surrogate"; return false; }
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: err = "invalid escape"; return false;
                }
            } else {
                out.push_back(c);
            }
        }
        err = "unterminated string";
        return false;
    }
    bool parse_val(JsonVal & out, std::string & err) {
        skip_ws();
        if (pos_ >= s_.size()) { err = "unexpected EOF"; return false; }
        char c = s_[pos_];
        if (c == '"') {
            out.kind = JsonVal::Kind::String;
            return parse_string(out.sval, err);
        }
        if (c == '{') {
            ++pos_;
            out.kind = JsonVal::Kind::Object;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
            while (true) {
                skip_ws();
                std::string key;
                if (!parse_string(key, err)) return false;
                skip_ws();
                if (pos_ >= s_.size() || s_[pos_] != ':') { err = "expected ':'"; return false; }
                ++pos_;
                JsonVal val;
                if (!parse_val(val, err)) return false;
                out.obj[std::move(key)] = std::move(val);
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == '}') { ++pos_; return true; }
                err = "expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++pos_;
            out.kind = JsonVal::Kind::Array;
            skip_ws();
            if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
            while (true) {
                JsonVal val;
                if (!parse_val(val, err)) return false;
                out.arr.push_back(std::move(val));
                skip_ws();
                if (pos_ < s_.size() && s_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < s_.size() && s_[pos_] == ']') { ++pos_; return true; }
                err = "expected ',' or ']'";
                return false;
            }
        }
        if (s_.compare(pos_, 4, "true") == 0) { pos_ += 4; out.kind = JsonVal::Kind::Bool; out.bval = true; return true; }
        if (s_.compare(pos_, 5, "false") == 0) { pos_ += 5; out.kind = JsonVal::Kind::Bool; out.bval = false; return true; }
        if (s_.compare(pos_, 4, "null") == 0) { pos_ += 4; out.kind = JsonVal::Kind::Null; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            size_t start = pos_;
            bool is_float = false;
            if (s_[pos_] == '-') ++pos_;
            while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            if (pos_ < s_.size() && s_[pos_] == '.') {
                is_float = true; ++pos_;
                while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            }
            if (pos_ < s_.size() && (s_[pos_] == 'e' || s_[pos_] == 'E')) {
                is_float = true; ++pos_;
                if (pos_ < s_.size() && (s_[pos_] == '+' || s_[pos_] == '-')) ++pos_;
                while (pos_ < s_.size() && std::isdigit(static_cast<unsigned char>(s_[pos_]))) ++pos_;
            }
            std::string num = s_.substr(start, pos_ - start);
            if (is_float) {
                out.kind = JsonVal::Kind::Double;
                out.dval = std::strtod(num.c_str(), nullptr);
            } else {
                out.kind = JsonVal::Kind::Int;
                out.ival = std::strtoll(num.c_str(), nullptr, 10);
            }
            return true;
        }
        err = std::string("unexpected char '") + c + "'";
        return false;
    }
    const std::string & s_;
    size_t              pos_ = 0;
};

} // namespace

Sha256::Sha256() {
    state_[0] = 0x6a09e667u; state_[1] = 0xbb67ae85u; state_[2] = 0x3c6ef372u; state_[3] = 0xa54ff53au;
    state_[4] = 0x510e527fu; state_[5] = 0x9b05688cu; state_[6] = 0x1f83d9abu; state_[7] = 0x5be0cd19u;
}

void Sha256::transform(const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
               (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
               (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
               (static_cast<uint32_t>(block[4 * i + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
        uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
    uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t temp1 = h + S1 + ch + kSha256K[i] + w[i];
        uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
        uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        uint32_t temp2 = S0 + maj;
        h = g; g = f; f = e; e = d + temp1;
        d = c; c = b; b = a; a = temp1 + temp2;
    }
    state_[0] += a; state_[1] += b; state_[2] += c; state_[3] += d;
    state_[4] += e; state_[5] += f; state_[6] += g; state_[7] += h;
}

void Sha256::update(const uint8_t * data, size_t len) {
    total_bits_ += static_cast<uint64_t>(len) * 8ULL;
    size_t off = 0;
    if (buf_len_ > 0) {
        size_t take = std::min(64 - buf_len_, len);
        std::memcpy(buf_ + buf_len_, data, take);
        buf_len_ += take;
        off += take;
        if (buf_len_ == 64) { transform(buf_); buf_len_ = 0; }
    }
    while (off + 64 <= len) { transform(data + off); off += 64; }
    if (off < len) { buf_len_ = len - off; std::memcpy(buf_, data + off, buf_len_); }
}

void Sha256::update_u32_le(uint32_t v) {
    uint8_t b[4] = {
        static_cast<uint8_t>(v & 0xFFu), static_cast<uint8_t>((v >> 8u) & 0xFFu),
        static_cast<uint8_t>((v >> 16u) & 0xFFu), static_cast<uint8_t>((v >> 24u) & 0xFFu)
    };
    update(b, 4);
}

std::string Sha256::final_hex() {
    uint64_t bits = total_bits_;
    uint8_t pad = 0x80u, zero = 0x00u;
    update(&pad, 1);
    while (buf_len_ != 56) update(&zero, 1);
    uint8_t len_be[8];
    for (int i = 0; i < 8; ++i) len_be[i] = static_cast<uint8_t>((bits >> (56 - 8 * i)) & 0xFFu);
    update(len_be, 8);
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i)
        for (int s = 28; s >= 0; s -= 4)
            out.push_back(hex[(state_[i] >> s) & 0xFu]);
    return out;
}

std::string sha256_bytes(const uint8_t * data, size_t len) {
    Sha256 h;
    if (data && len > 0) h.update(data, len);
    return h.final_hex();
}

std::string sha256_string(const std::string & s) {
    return sha256_bytes(reinterpret_cast<const uint8_t *>(s.data()), s.size());
}

std::string sha256_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    Sha256 h;
    std::vector<uint8_t> buf(1024 * 1024);
    while (f) {
        f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
        std::streamsize n = f.gcount();
        if (n > 0) h.update(buf.data(), static_cast<size_t>(n));
    }
    return h.final_hex();
}

std::string compute_vocab_sha256(const std::vector<std::string> & id_to_piece,
                                 int32_t                          bos_id,
                                 int32_t                          eos_id) {
    Sha256 h;
    const char tag[] = "opengp-vocab-v1";
    h.update(tag, sizeof(tag));
    h.update_u32_le(static_cast<uint32_t>(id_to_piece.size()));
    h.update_i32_le(bos_id);
    h.update_i32_le(eos_id);
    for (const std::string & piece : id_to_piece) {
        h.update_u32_le(static_cast<uint32_t>(piece.size()));
        if (!piece.empty()) h.update(piece.data(), piece.size());
    }
    return h.final_hex();
}

bool NpzWriter::add_raw(const std::string & name, const std::string & descr,
                        const std::vector<size_t> & shape, const void * data, size_t nbytes) {
    std::string shape_str = "(";
    for (size_t i = 0; i < shape.size(); ++i) {
        shape_str += std::to_string(shape[i]);
        if (shape.size() == 1 || i + 1 < shape.size()) shape_str += ",";
    }
    shape_str += ")";
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': " + shape_str + ", }";
    size_t pad = 64 - ((10 + dict.size() + 1) % 64);
    if (pad == 64) pad = 0;
    dict.append(pad, ' ');
    dict.push_back('\n');

    Entry entry;
    entry.filename = name + ".npy";
    entry.bytes.reserve(10 + dict.size() + nbytes);
    static const uint8_t kMagic[6] = { 0x93, 'N', 'U', 'M', 'P', 'Y' };
    entry.bytes.insert(entry.bytes.end(), kMagic, kMagic + 6);
    entry.bytes.push_back(1);
    entry.bytes.push_back(0);
    write_u16_le(entry.bytes, static_cast<uint16_t>(dict.size()));
    entry.bytes.insert(entry.bytes.end(), dict.begin(), dict.end());
    if (nbytes > 0 && data) {
        const auto * p = static_cast<const uint8_t *>(data);
        entry.bytes.insert(entry.bytes.end(), p, p + nbytes);
    }
    entry.crc = compute_crc32(entry.bytes.data(), entry.bytes.size());
    for (auto & existing : entries_) {
        if (existing.filename == entry.filename) { existing = std::move(entry); return true; }
    }
    entries_.push_back(std::move(entry));
    return true;
}

bool NpzWriter::add_f32(const std::string & name, const float * data, const std::vector<size_t> & shape) {
    size_t n = 1; for (size_t d : shape) n *= d;
    return add_raw(name, "<f4", shape, data, n * sizeof(float));
}
bool NpzWriter::add_f64(const std::string & name, const double * data, const std::vector<size_t> & shape) {
    size_t n = 1; for (size_t d : shape) n *= d;
    return add_raw(name, "<f8", shape, data, n * sizeof(double));
}
bool NpzWriter::add_i32(const std::string & name, const int32_t * data, const std::vector<size_t> & shape) {
    size_t n = 1; for (size_t d : shape) n *= d;
    return add_raw(name, "<i4", shape, data, n * sizeof(int32_t));
}
bool NpzWriter::add_i64(const std::string & name, const int64_t * data, const std::vector<size_t> & shape) {
    size_t n = 1; for (size_t d : shape) n *= d;
    return add_raw(name, "<i8", shape, data, n * sizeof(int64_t));
}
bool NpzWriter::add_utf32_scalar(const std::string & name, const std::string & s) {
    std::vector<uint32_t> cps = utf8_to_utf32(s);
    if (cps.empty()) cps.push_back(0);
    return add_raw(name, "<U" + std::to_string(cps.size()), {}, cps.data(), cps.size() * sizeof(uint32_t));
}

bool NpzWriter::save(const std::string & path) const {
    const size_t slash = path.find_last_of('/');
    if (slash != std::string::npos) ensure_directory(path.substr(0, slash));
    const std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out) return false;

    std::vector<uint64_t> offsets;
    uint64_t offset = 0;
    for (const auto & e : entries_) {
        offsets.push_back(offset);
        const uint64_t sz = e.bytes.size();
        const bool z64 = (sz >= 0xFFFFFFFFULL);
        std::vector<uint8_t> lh;
        write_u32_le(lh, 0x04034b50u);
        write_u16_le(lh, z64 ? 45 : 20);
        write_u16_le(lh, 0); write_u16_le(lh, 0); write_u16_le(lh, 0); write_u16_le(lh, 0);
        write_u32_le(lh, e.crc);
        write_u32_le(lh, z64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u32_le(lh, z64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u16_le(lh, static_cast<uint16_t>(e.filename.size()));
        write_u16_le(lh, z64 ? 20 : 0);
        lh.insert(lh.end(), e.filename.begin(), e.filename.end());
        if (z64) { write_u16_le(lh, 0x0001u); write_u16_le(lh, 16); write_u64_le(lh, sz); write_u64_le(lh, sz); }
        out.write(reinterpret_cast<const char *>(lh.data()), static_cast<std::streamsize>(lh.size()));
        if (!e.bytes.empty())
            out.write(reinterpret_cast<const char *>(e.bytes.data()), static_cast<std::streamsize>(e.bytes.size()));
        offset += lh.size() + sz;
    }

    const uint64_t cd_off = offset;
    std::vector<uint8_t> cd;
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto & e = entries_[i];
        const uint64_t sz = e.bytes.size(), off = offsets[i];
        const bool z64 = (sz >= 0xFFFFFFFFULL || off >= 0xFFFFFFFFULL);
        std::vector<uint8_t> ex;
        if (z64) { write_u16_le(ex, 0x0001u); write_u16_le(ex, 24); write_u64_le(ex, sz); write_u64_le(ex, sz); write_u64_le(ex, off); }
        write_u32_le(cd, 0x02014b50u);
        write_u16_le(cd, z64 ? 45 : 20); write_u16_le(cd, z64 ? 45 : 20);
        write_u16_le(cd, 0); write_u16_le(cd, 0); write_u16_le(cd, 0); write_u16_le(cd, 0);
        write_u32_le(cd, e.crc);
        write_u32_le(cd, z64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u32_le(cd, z64 ? 0xFFFFFFFFu : static_cast<uint32_t>(sz));
        write_u16_le(cd, static_cast<uint16_t>(e.filename.size()));
        write_u16_le(cd, static_cast<uint16_t>(ex.size()));
        write_u16_le(cd, 0); write_u16_le(cd, 0); write_u16_le(cd, 0); write_u32_le(cd, 0);
        write_u32_le(cd, z64 ? 0xFFFFFFFFu : static_cast<uint32_t>(off));
        cd.insert(cd.end(), e.filename.begin(), e.filename.end());
        cd.insert(cd.end(), ex.begin(), ex.end());
    }
    out.write(reinterpret_cast<const char *>(cd.data()), static_cast<std::streamsize>(cd.size()));

    const uint64_t cd_sz = cd.size();
    const bool ez64 = (cd_off >= 0xFFFFFFFFULL || cd_sz >= 0xFFFFFFFFULL || entries_.size() >= 0xFFFFu);
    if (ez64) {
        std::vector<uint8_t> z64;
        write_u32_le(z64, 0x06064b50u); write_u64_le(z64, 44); write_u16_le(z64, 45); write_u16_le(z64, 45);
        write_u32_le(z64, 0); write_u32_le(z64, 0);
        write_u64_le(z64, entries_.size()); write_u64_le(z64, entries_.size());
        write_u64_le(z64, cd_sz); write_u64_le(z64, cd_off);
        write_u32_le(z64, 0x07064b50u); write_u32_le(z64, 0);
        write_u64_le(z64, cd_off + cd_sz); write_u32_le(z64, 1);
        out.write(reinterpret_cast<const char *>(z64.data()), static_cast<std::streamsize>(z64.size()));
    }
    std::vector<uint8_t> eocd;
    write_u32_le(eocd, 0x06054b50u); write_u16_le(eocd, 0); write_u16_le(eocd, 0);
    write_u16_le(eocd, ez64 ? 0xFFFFu : static_cast<uint16_t>(entries_.size()));
    write_u16_le(eocd, ez64 ? 0xFFFFu : static_cast<uint16_t>(entries_.size()));
    write_u32_le(eocd, ez64 ? 0xFFFFFFFFu : static_cast<uint32_t>(cd_sz));
    write_u32_le(eocd, ez64 ? 0xFFFFFFFFu : static_cast<uint32_t>(cd_off));
    write_u16_le(eocd, 0);
    out.write(reinterpret_cast<const char *>(eocd.data()), static_cast<std::streamsize>(eocd.size()));
    out.flush();
    if (!out.good()) { out.close(); std::remove(tmp.c_str()); return false; }
    out.close();
    if (std::rename(tmp.c_str(), path.c_str()) != 0) { std::remove(tmp.c_str()); return false; }
    return true;
}

bool parse_json(const std::string & input, JsonVal & out, std::string & err) {
    JsonParser p(input);
    return p.parse(out, err);
}

std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

bool load_cases_jsonl(const std::string & path, std::vector<EvalCase> & out, std::string & err) {
    std::ifstream f(path);
    if (!f) { err = "Cannot open " + path; return false; }
    out.clear();
    std::string line;
    size_t lineno = 0;
    while (std::getline(f, line)) {
        ++lineno;
        bool all_ws = true;
        for (char c : line) if (!std::isspace(static_cast<unsigned char>(c))) { all_ws = false; break; }
        if (all_ws) continue;
        JsonVal v;
        std::string jerr;
        if (!parse_json(line, v, jerr) || v.kind != JsonVal::Kind::Object) {
            err = "Line " + std::to_string(lineno) + ": " + jerr;
            return false;
        }
        EvalCase c;
        if (const auto * x = v.get("id")) c.id = x->as_string();
        if (const auto * x = v.get("suite")) c.suite = x->as_string("default");
        if (const auto * x = v.get("text")) c.text = x->as_string();
        if (const auto * x = v.get("vocab_sha256")) c.vocab_sha256 = x->as_string();
        if (const auto * x = v.get("max_tokens")) c.max_tokens = static_cast<int>(x->as_int(128));
        if (const auto * m = v.get("messages"); m && m->kind == JsonVal::Kind::Array) {
            for (const auto & item : m->arr) {
                ChatTurn t;
                if (const auto * r = item.get("role")) t.role = r->as_string();
                if (const auto * ct = item.get("content")) t.content = ct->as_string();
                c.messages.push_back(std::move(t));
            }
        }
        if (const auto * arr = v.get("ids"); arr && arr->kind == JsonVal::Kind::Array) {
            for (const auto & x : arr->arr) c.ids.push_back(static_cast<int32_t>(x.as_int()));
        }
        if (const auto * arr = v.get("positions"); arr && arr->kind == JsonVal::Kind::Array) {
            for (const auto & x : arr->arr) c.positions.push_back(static_cast<int32_t>(x.as_int()));
        }
        if (c.id.empty()) c.id = "case_" + std::to_string(out.size());
        out.push_back(std::move(c));
    }
    return true;
}

double compute_target_logprob_f64(const float * logits, size_t vocab_size, int32_t target_id) {
    if (!logits || vocab_size == 0 || target_id < 0 || static_cast<size_t>(target_id) >= vocab_size) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    double max_val = -std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < vocab_size; ++i) {
        double v = static_cast<double>(logits[i]);
        if (!std::isfinite(v)) return std::numeric_limits<double>::quiet_NaN();
        if (v > max_val) max_val = v;
    }
    double sum_exp = 0.0;
    for (size_t i = 0; i < vocab_size; ++i) sum_exp += std::exp(static_cast<double>(logits[i]) - max_val);
    double lp = static_cast<double>(logits[target_id]) - (max_val + std::log(sum_exp));
    return (lp > 0.0 && lp < 1e-12) ? 0.0 : lp;
}

bool ensure_directory(const std::string & dir_path) {
    if (dir_path.empty()) return true;
    std::string cur;
    size_t pos = 0;
    if (dir_path[0] == '/') { cur = "/"; pos = 1; }
    while (pos <= dir_path.size()) {
        size_t next = dir_path.find('/', pos);
        std::string part = (next == std::string::npos) ? dir_path.substr(pos) : dir_path.substr(pos, next - pos);
        if (!part.empty()) {
            if (!cur.empty() && cur.back() != '/') cur.push_back('/');
            cur += part;
            if (::mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
        }
        if (next == std::string::npos) break;
        pos = next + 1;
    }
    return true;
}

std::vector<std::string> split_csv(const std::string & csv) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < csv.size()) {
        size_t comma = csv.find(',', pos);
        std::string tok = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) tok.erase(tok.begin());
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) tok.pop_back();
        if (!tok.empty()) out.push_back(std::move(tok));
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    return out;
}

} // namespace eval_native
