#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace eval_native {

// -----------------------------------------------------------------------------
// Self-contained SHA-256 + canonical cross-engine vocab hash
// -----------------------------------------------------------------------------
class Sha256 {
public:
    Sha256();
    void update(const uint8_t * data, size_t len);
    void update(const char * data, size_t len) {
        update(reinterpret_cast<const uint8_t *>(data), len);
    }
    void update_u32_le(uint32_t v);
    void update_i32_le(int32_t v) { update_u32_le(static_cast<uint32_t>(v)); }
    std::string final_hex();

private:
    void transform(const uint8_t block[64]);
    uint32_t state_[8];
    uint64_t total_bits_ = 0;
    uint8_t  buf_[64];
    size_t   buf_len_ = 0;
};

std::string sha256_bytes(const uint8_t * data, size_t len);
std::string sha256_string(const std::string & s);
std::string sha256_file(const std::string & path);

// Canonical vocabulary digest shared across llama_eval_exporter & OpenGP (v2: ordered pieces only,
// ignoring engine-defaulted bos_id/eos_id).
std::string compute_vocab_sha256(const std::vector<std::string> & id_to_piece,
                                 int32_t                          bos_id = -1,
                                 int32_t                          eos_id = -1);

// -----------------------------------------------------------------------------
// Zero-dependency NumPy .npz writer (ZIP_STORED + NPY v1.0, ZIP64-capable)
// -----------------------------------------------------------------------------
class NpzWriter {
public:
    bool add_f32(const std::string & name, const float * data, const std::vector<size_t> & shape);
    bool add_f64(const std::string & name, const double * data, const std::vector<size_t> & shape);
    bool add_i32(const std::string & name, const int32_t * data, const std::vector<size_t> & shape);
    bool add_i64(const std::string & name, const int64_t * data, const std::vector<size_t> & shape);
    bool add_utf32_scalar(const std::string & name, const std::string & s);
    bool save(const std::string & path) const;

private:
    struct Entry {
        std::string          filename;
        std::vector<uint8_t> bytes;
        uint32_t             crc = 0;
    };
    bool add_raw(const std::string &         name,
                 const std::string &         descr,
                 const std::vector<size_t> & shape,
                 const void *                data,
                 size_t                      nbytes);
    std::vector<Entry> entries_;
};

// -----------------------------------------------------------------------------
// Minimal JSON value (for reading frozen cases.jsonl and writing manifests)
// -----------------------------------------------------------------------------
struct JsonVal {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind                          kind = Kind::Null;
    bool                          bval = false;
    int64_t                       ival = 0;
    double                        dval = 0.0;
    std::string                   sval;
    std::vector<JsonVal>          arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal * get(const std::string & key) const {
        if (kind != Kind::Object) return nullptr;
        auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
    std::string as_string(const std::string & def = "") const {
        return kind == Kind::String ? sval : def;
    }
    int64_t as_int(int64_t def = 0) const {
        if (kind == Kind::Int) return ival;
        if (kind == Kind::Double) return static_cast<int64_t>(dval);
        return def;
    }
    double as_double(double def = 0.0) const {
        if (kind == Kind::Double) return dval;
        if (kind == Kind::Int) return static_cast<double>(ival);
        return def;
    }
    bool as_bool(bool def = false) const {
        return kind == Kind::Bool ? bval : def;
    }
};

bool parse_json(const std::string & input, JsonVal & out, std::string & err);
std::string json_escape(const std::string & s);

// -----------------------------------------------------------------------------
// Frozen evaluation case structures
// -----------------------------------------------------------------------------
struct ChatTurn {
    std::string role;
    std::string content;
};

struct EvalCase {
    std::string           id;
    std::string           suite = "default";
    std::string           text;       // Optional raw text (for corpus tokenization)
    std::vector<ChatTurn> messages;   // Chat messages (tokenize / generate)
    std::vector<int32_t>  ids;        // Frozen token IDs (forced_tokens / generate)
    std::vector<int32_t>  positions;  // Zero-based prediction positions
    std::string           vocab_sha256;
    int                   max_tokens = 128;
};

bool load_cases_jsonl(const std::string & path, std::vector<EvalCase> & out, std::string & err);

double compute_target_logprob_f64(const float * logits, size_t vocab_size, int32_t target_id);
bool ensure_directory(const std::string & dir_path);
std::vector<std::string> split_csv(const std::string & csv);

} // namespace eval_native
