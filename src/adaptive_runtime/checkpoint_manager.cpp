
#include "adaptive_runtime/checkpoint_manager.h"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <cstdlib>
#include <utility>
namespace q4 {
namespace adaptive {

namespace {

constexpr char MAGIC[8] = {
    'Q', '4', 'C', 'K', 'P', 'T', '2', '\0'
};

constexpr std::uint64_t MAX_MODEL_ID_LENGTH = 4096;
constexpr std::uint64_t MAX_FINGERPRINT_LENGTH = 4096;

void set_error(
    std::string* error,
    const std::string& message
) {
    if (error) {
        *error = message;
    }
}

void append_u32(
    std::vector<std::uint8_t>& out,
    std::uint32_t value
) {
    for (unsigned i = 0; i < 4; ++i) {
        out.push_back(
            static_cast<std::uint8_t>(
                (value >> (i * 8)) & 0xff
            )
        );
    }
}

void append_u64(
    std::vector<std::uint8_t>& out,
    std::uint64_t value
) {
    for (unsigned i = 0; i < 8; ++i) {
        out.push_back(
            static_cast<std::uint8_t>(
                (value >> (i * 8)) & 0xff
            )
        );
    }
}

bool read_u32(
    const std::vector<std::uint8_t>& data,
    std::size_t& offset,
    std::uint32_t& value
) {
    if (offset > data.size() ||
        data.size() - offset < 4) {
        return false;
    }

    value = 0;

    for (unsigned i = 0; i < 4; ++i) {
        value |=
            std::uint32_t(data[offset++]) << (i * 8);
    }

    return true;
}

bool read_u64(
    const std::vector<std::uint8_t>& data,
    std::size_t& offset,
    std::uint64_t& value
) {
    if (offset > data.size() ||
        data.size() - offset < 8) {
        return false;
    }

    value = 0;

    for (unsigned i = 0; i < 8; ++i) {
        value |=
            std::uint64_t(data[offset++]) << (i * 8);
    }

    return true;
}

bool append_string(
    std::vector<std::uint8_t>& out,
    const std::string& value
) {
    if (value.size() >
        std::numeric_limits<std::uint32_t>::max()) {
        return false;
    }

    out.insert(
        out.end(),
        value.begin(),
        value.end()
    );

    return true;
}

bool read_string(
    const std::vector<std::uint8_t>& data,
    std::size_t& offset,
    std::uint32_t length,
    std::string& output
) {
    if (offset > data.size() ||
        data.size() - offset < length) {
        return false;
    }

    output.assign(
        reinterpret_cast<const char*>(data.data() + offset),
        length
    );

    offset += length;
    return true;
}

bool write_all(
    int fd,
    const std::uint8_t* data,
    std::size_t size
) {
    std::size_t written = 0;

    while (written < size) {
        const ssize_t result = ::write(
            fd,
            data + written,
            size - written
        );

        if (result < 0) {
            if (errno == EINTR) {
                continue;
            }

            return false;
        }

        if (result == 0) {
            return false;
        }

        written += static_cast<std::size_t>(result);
    }

    return true;
}

bool sync_parent_directory(
    const std::string& path
) {
    const std::size_t slash = path.find_last_of('/');

    std::string directory;

    if (slash == std::string::npos) {
        directory = ".";
    } else if (slash == 0) {
        directory = "/";
    } else {
        directory = path.substr(0, slash);
    }

    const int fd = ::open(
        directory.c_str(),
        O_RDONLY | O_DIRECTORY
    );

    if (fd < 0) {
        return false;
    }

    const bool ok = (::fsync(fd) == 0);
    ::close(fd);

    return ok;
}

}

std::uint32_t CheckpointManager::crc32(
    const void* data,
    std::size_t size
) {
    const auto* bytes =
        static_cast<const std::uint8_t*>(data);

    std::uint32_t crc = 0xffffffffu;

    for (std::size_t i = 0; i < size; ++i) {
        crc ^= bytes[i];

        for (unsigned bit = 0; bit < 8; ++bit) {
            const std::uint32_t mask =
                0u - (crc & 1u);

            crc = (crc >> 1) ^
                  (0xedb88320u & mask);
        }
    }

    return ~crc;
}

bool CheckpointManager::save(
    const std::string& path,
    const CheckpointMetadata& metadata,
    const void* payload,
    std::size_t payload_size,
    std::string* error
) {
    if (path.empty()) {
        set_error(error, "percorso checkpoint vuoto");
        return false;
    }

    if (metadata.model_id.size() > MAX_MODEL_ID_LENGTH) {
        set_error(error, "model_id troppo lungo");
        return false;
    }

    if (metadata.hardware_fingerprint.size() >
        MAX_FINGERPRINT_LENGTH) {
        set_error(error, "hardware_fingerprint troppo lungo");
        return false;
    }

    if (payload_size != 0 && payload == nullptr) {
        set_error(error, "payload nullo con dimensione non zero");
        return false;
    }

    if (payload_size >
        std::numeric_limits<std::uint64_t>::max()) {
        set_error(error, "payload troppo grande");
        return false;
    }

    std::vector<std::uint8_t> file;

    // Header.
    file.insert(
        file.end(),
        MAGIC,
        MAGIC + sizeof(MAGIC)
    );

    append_u32(file, FORMAT_VERSION);
    append_u32(file, metadata.state_schema);
    append_u32(file, metadata.flags);

    append_u32(
        file,
        static_cast<std::uint32_t>(
            metadata.model_id.size()
        )
    );

    append_u32(
        file,
        static_cast<std::uint32_t>(
            metadata.hardware_fingerprint.size()
        )
    );

    append_u64(file, metadata.token_position);
    append_u64(file, static_cast<std::uint64_t>(payload_size));

    // Metadati testuali.
    append_string(file, metadata.model_id);
    append_string(file, metadata.hardware_fingerprint);

    // Payload opaco.
    if (payload_size != 0) {
        const auto* bytes =
            static_cast<const std::uint8_t*>(payload);

        file.insert(
            file.end(),
            bytes,
            bytes + payload_size
        );
    }

    // CRC dell'intero contenuto precedente.
    const std::uint32_t checksum =
        crc32(file.data(), file.size());

    append_u32(file, checksum);

    // Scrittura atomica: il file temporaneo è nella
    // stessa directory del checkpoint definitivo.
    std::string temp_path = path + ".tmp.XXXXXX";

    std::vector<char> temp_name(
        temp_path.begin(),
        temp_path.end()
    );

    temp_name.push_back('\0');

    const int fd = ::mkstemp(temp_name.data());

    if (fd < 0) {
        set_error(
            error,
            "mkstemp fallito: " + std::string(std::strerror(errno))
        );

        return false;
    }

    const std::string actual_temp_path(temp_name.data());

    bool ok = write_all(fd, file.data(), file.size());

    if (ok && ::fsync(fd) != 0) {
        ok = false;
    }

    const int close_result = ::close(fd);

    if (close_result != 0) {
        ok = false;
    }

    if (!ok) {
        const std::string message =
            "scrittura checkpoint fallita";

        ::unlink(actual_temp_path.c_str());

        set_error(error, message);
        return false;
    }

    if (::rename(
            actual_temp_path.c_str(),
            path.c_str()
        ) != 0) {

        const std::string message =
            "rename checkpoint fallito: " +
            std::string(std::strerror(errno));

        ::unlink(actual_temp_path.c_str());

        set_error(error, message);
        return false;
    }

    // Best effort: rende persistente anche la modifica
    // alla directory dopo il rename.
    sync_parent_directory(path);

    if (error) {
        error->clear();
    }

    return true;
}

bool CheckpointManager::load(
    const std::string& path,
    const CheckpointLoadOptions& options,
    CheckpointData& output,
    std::string* error
) {
    output = CheckpointData{};

    std::ifstream input(
        path,
        std::ios::binary | std::ios::ate
    );

    if (!input) {
        set_error(error, "impossibile aprire checkpoint");
        return false;
    }

    const std::streamoff file_size = input.tellg();

    if (file_size < 0) {
        set_error(error, "dimensione checkpoint non valida");
        return false;
    }

    // Il payload non può superare il limite configurato.
    // Aggiungiamo un margine per header e metadati.
    constexpr std::uint64_t MAX_OVERHEAD = 1024ull * 1024ull;

    if (options.max_payload_bytes >
        std::numeric_limits<std::uint64_t>::max() -
            MAX_OVERHEAD) {
        set_error(error, "limite payload non valido");
        return false;
    }

    const std::uint64_t max_file_size =
        options.max_payload_bytes + MAX_OVERHEAD;

    if (static_cast<std::uint64_t>(file_size) >
        max_file_size) {
        set_error(error, "checkpoint oltre il limite consentito");
        return false;
    }

    if (file_size < 48) {
        set_error(error, "checkpoint troppo piccolo");
        return false;
    }

    std::vector<std::uint8_t> file(
        static_cast<std::size_t>(file_size)
    );

    input.seekg(0, std::ios::beg);

    input.read(
        reinterpret_cast<char*>(file.data()),
        static_cast<std::streamsize>(file.size())
    );

    if (!input) {
        set_error(error, "lettura checkpoint incompleta");
        return false;
    }

    // CRC finale.
    const std::size_t checksum_offset = file.size() - 4;

    std::size_t crc_read_offset = checksum_offset;
    std::uint32_t stored_crc = 0;

    if (!read_u32(file, crc_read_offset, stored_crc)) {
        set_error(error, "checksum mancante");
        return false;
    }

    const std::uint32_t computed_crc =
        crc32(file.data(), checksum_offset);

    if (stored_crc != computed_crc) {
        set_error(error, "checkpoint corrotto: CRC32 non valido");
        return false;
    }

    // Magic.
    if (std::memcmp(
            file.data(),
            MAGIC,
            sizeof(MAGIC)
        ) != 0) {
        set_error(error, "magic checkpoint non riconosciuto");
        return false;
    }

    std::size_t offset = sizeof(MAGIC);

    std::uint32_t version = 0;
    std::uint32_t schema = 0;
    std::uint32_t flags = 0;
    std::uint32_t model_length = 0;
    std::uint32_t fingerprint_length = 0;

    std::uint64_t token_position = 0;
    std::uint64_t payload_length = 0;

    if (!read_u32(file, offset, version) ||
        !read_u32(file, offset, schema) ||
        !read_u32(file, offset, flags) ||
        !read_u32(file, offset, model_length) ||
        !read_u32(file, offset, fingerprint_length) ||
        !read_u64(file, offset, token_position) ||
        !read_u64(file, offset, payload_length)) {

        set_error(error, "header checkpoint incompleto");
        return false;
    }

    if (version != FORMAT_VERSION) {
        set_error(error, "versione checkpoint non supportata");
        return false;
    }

    if (model_length > MAX_MODEL_ID_LENGTH ||
        fingerprint_length > MAX_FINGERPRINT_LENGTH) {
        set_error(error, "metadati checkpoint oltre il limite");
        return false;
    }

    if (payload_length > options.max_payload_bytes) {
        set_error(error, "payload oltre il limite configurato");
        return false;
    }

    CheckpointMetadata metadata;

    metadata.state_schema = schema;
    metadata.flags = flags;
    metadata.token_position = token_position;

    if (!read_string(
            file,
            offset,
            model_length,
            metadata.model_id
        ) ||
        !read_string(
            file,
            offset,
            fingerprint_length,
            metadata.hardware_fingerprint
        )) {

        set_error(error, "metadati checkpoint incompleti");
        return false;
    }

    // Verifica che la lunghezza dichiarata corrisponda
    // esattamente alla dimensione effettiva del file.
    if (offset > checksum_offset ||
        payload_length != checksum_offset - offset) {
        set_error(error, "dimensione payload incoerente");
        return false;
    }

    if (!options.expected_model_id.empty() &&
        metadata.model_id != options.expected_model_id) {
        set_error(error, "checkpoint appartenente a un altro modello");
        return false;
    }

    if (options.expected_state_schema != 0 &&
        metadata.state_schema != options.expected_state_schema) {
        set_error(error, "schema dello stato incompatibile");
        return false;
    }

    if (options.require_hardware_match &&
        !options.expected_hardware_fingerprint.empty() &&
        metadata.hardware_fingerprint !=
            options.expected_hardware_fingerprint) {
        set_error(error, "fingerprint hardware incompatibile");
        return false;
    }

    output.metadata = std::move(metadata);

    output.payload.assign(
        file.begin() + static_cast<std::ptrdiff_t>(offset),
        file.begin() + static_cast<std::ptrdiff_t>(checksum_offset)
    );

    if (error) {
        error->clear();
    }

    return true;
}

bool CheckpointManager::load(
    const std::string& path,
    CheckpointData& output,
    std::string* error
) {
    return load(
        path,
        CheckpointLoadOptions{},
        output,
        error
    );
}

}
}
