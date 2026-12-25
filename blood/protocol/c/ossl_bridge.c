/* Verified OpenSSL 3.x C-ABI bridge for agent-iphone Blood port.
 *
 * Security guardrail: all iOS RemotePairing / SRP-6a / Ed25519 / X25519 /
 * HKDF-SHA256 / HKDF-SHA512 / ChaCha20-Poly1305 / TLS 1.2 PSK / TLS 1.3
 * primitives route strictly through verified OpenSSL (libssl / libcrypto)
 * rather than unaudited Blood std.crypto or pkg/tls.
 */
#include <arpa/inet.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include <openssl/bn.h>
#include <openssl/core_names.h>
#include <openssl/crypto.h>
#include <openssl/ec.h>
#include <openssl/ecdsa.h>
#include <openssl/evp.h>
#include <openssl/hmac.h>
#include <openssl/kdf.h>
#include <openssl/opensslv.h>
#include <openssl/param_build.h>
#include <openssl/rand.h>
#include <openssl/sha.h>
#include <openssl/ssl.h>
#include <openssl/x509v3.h>

uint64_t aiph_ossl_version_num(void) {
    return (uint64_t)OpenSSL_version_num();
}

int32_t aiph_ossl_rand_bytes(uint8_t *out, size_t out_len) {
    if (out_len == 0) {
        return 0;
    }
    if (out == NULL || out_len > (size_t)INT32_MAX) {
        return -1;
    }
    return RAND_bytes(out, (int)out_len) == 1 ? 0 : -2;
}

int32_t aiph_ossl_sha256(
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    if (out_ptr == NULL || out_len < 32) {
        return -1;
    }
    if (in_len > 0 && in_ptr == NULL) {
        return -1;
    }
    unsigned int md_len = 0;
    if (EVP_Digest(in_ptr, in_len, out_ptr, &md_len, EVP_sha256(), NULL) != 1 || md_len != 32) {
        return -2;
    }
    return 0;
}

int32_t aiph_ossl_sha512(
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    if (out_ptr == NULL || out_len < 64) {
        return -1;
    }
    if (in_len > 0 && in_ptr == NULL) {
        return -1;
    }
    unsigned int md_len = 0;
    if (EVP_Digest(in_ptr, in_len, out_ptr, &md_len, EVP_sha512(), NULL) != 1 || md_len != 64) {
        return -2;
    }
    return 0;
}

int32_t aiph_ossl_sha1(
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    if (out_ptr == NULL || out_len < 20) {
        return -1;
    }
    if (in_len > 0 && in_ptr == NULL) {
        return -1;
    }
    unsigned int md_len = 0;
    if (EVP_Digest(in_ptr, in_len, out_ptr, &md_len, EVP_sha1(), NULL) != 1 || md_len != 20) {
        return -2;
    }
    return 0;
}

int32_t aiph_ossl_md5(
    const uint8_t *in_ptr,
    size_t in_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    if (out_ptr == NULL || out_len < 16) {
        return -1;
    }
    if (in_len > 0 && in_ptr == NULL) {
        return -1;
    }
    unsigned int md_len = 0;
    if (EVP_Digest(in_ptr, in_len, out_ptr, &md_len, EVP_md5(), NULL) != 1 || md_len != 16) {
        return -2;
    }
    return 0;
}

int32_t aiph_ossl_hmac_sha256(
    const uint8_t *key_ptr,
    size_t key_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    if (out_ptr == NULL || out_len < 32) {
        return -1;
    }
    if ((key_len > 0 && key_ptr == NULL) || (msg_len > 0 && msg_ptr == NULL) || key_len > (size_t)INT32_MAX) {
        return -1;
    }
    unsigned int md_len = 0;
    uint8_t *res = HMAC(
        EVP_sha256(),
        key_ptr,
        (int)key_len,
        msg_ptr,
        msg_len,
        out_ptr,
        &md_len
    );
    if (res == NULL || md_len != 32) {
        return -2;
    }
    return 0;
}

static int32_t hkdf_common(
    const char *digest_name,
    const uint8_t *ikm_ptr,
    size_t ikm_len,
    const uint8_t *salt_ptr,
    size_t salt_len,
    const uint8_t *info_ptr,
    size_t info_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    if (out_ptr == NULL || out_len == 0) {
        return -1;
    }
    EVP_KDF *kdf = EVP_KDF_fetch(NULL, "HKDF", NULL);
    if (kdf == NULL) {
        return -2;
    }
    EVP_KDF_CTX *kctx = EVP_KDF_CTX_new(kdf);
    EVP_KDF_free(kdf);
    if (kctx == NULL) {
        return -2;
    }
    OSSL_PARAM params[5];
    size_t n = 0;
    params[n++] = OSSL_PARAM_construct_utf8_string(OSSL_KDF_PARAM_DIGEST, (char *)digest_name, 0);
    params[n++] = OSSL_PARAM_construct_octet_string(
        OSSL_KDF_PARAM_KEY,
        (void *)(ikm_ptr ? ikm_ptr : (const uint8_t *)""),
        ikm_len
    );
    params[n++] = OSSL_PARAM_construct_octet_string(
        OSSL_KDF_PARAM_SALT,
        (void *)(salt_ptr ? salt_ptr : (const uint8_t *)""),
        salt_len
    );
    params[n++] = OSSL_PARAM_construct_octet_string(
        OSSL_KDF_PARAM_INFO,
        (void *)(info_ptr ? info_ptr : (const uint8_t *)""),
        info_len
    );
    params[n++] = OSSL_PARAM_construct_end();

    int ok = EVP_KDF_derive(kctx, out_ptr, out_len, params);
    EVP_KDF_CTX_free(kctx);
    return ok == 1 ? 0 : -3;
}

int32_t aiph_ossl_hkdf_sha256(
    const uint8_t *ikm_ptr,
    size_t ikm_len,
    const uint8_t *salt_ptr,
    size_t salt_len,
    const uint8_t *info_ptr,
    size_t info_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    return hkdf_common("SHA256", ikm_ptr, ikm_len, salt_ptr, salt_len, info_ptr, info_len, out_ptr, out_len);
}

int32_t aiph_ossl_hkdf_sha512(
    const uint8_t *ikm_ptr,
    size_t ikm_len,
    const uint8_t *salt_ptr,
    size_t salt_len,
    const uint8_t *info_ptr,
    size_t info_len,
    uint8_t *out_ptr,
    size_t out_len
) {
    return hkdf_common("SHA512", ikm_ptr, ikm_len, salt_ptr, salt_len, info_ptr, info_len, out_ptr, out_len);
}

int32_t aiph_ossl_chacha20_poly1305_seal(
    const uint8_t *key_ptr,
    size_t key_len,
    const uint8_t *nonce_ptr,
    size_t nonce_len,
    const uint8_t *aad_ptr,
    size_t aad_len,
    const uint8_t *pt_ptr,
    size_t pt_len,
    uint8_t *out_ptr,
    size_t out_len,
    size_t *written_out
) {
    if (key_ptr == NULL || key_len != 32 || nonce_ptr == NULL || nonce_len != 12) {
        return -1;
    }
    if (out_ptr == NULL || out_len < pt_len + 16 || written_out == NULL) {
        return -1;
    }
    if (pt_len > (size_t)INT32_MAX || aad_len > (size_t)INT32_MAX) {
        return -1;
    }
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    if (ctx == NULL) {
        return -2;
    }
    int rc = -3;
    int len = 0;
    int total = 0;
    if (EVP_EncryptInit_ex(ctx, EVP_chacha20_poly1305(), NULL, NULL, NULL) != 1) {
        goto cleanup;
    }
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_AEAD_SET_IVLEN, 12, NULL) != 1) {
        goto cleanup;
    }
    if (EVP_EncryptInit_ex(ctx, NULL, NULL, key_ptr, nonce_ptr) != 1) {
        goto cleanup;
    }
    if (aad_len > 0) {
        if (EVP_EncryptUpdate(ctx, NULL, &len, aad_ptr, (int)aad_len) != 1) {
            goto cleanup;
        }
    }
    if (pt_len > 0) {
        if (EVP_EncryptUpdate(ctx, out_ptr, &len, pt_ptr, (int)pt_len) != 1) {
            goto cleanup;
        }
        total += len;
    }
    if (EVP_EncryptFinal_ex(ctx, out_ptr + total, &len) != 1) {
        goto cleanup;
    }
    total += len;
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_AEAD_GET_TAG, 16, out_ptr + total) != 1) {
        goto cleanup;
    }
    *written_out = (size_t)total + 16;
    rc = 0;
cleanup:
    EVP_CIPHER_CTX_free(ctx);
    return rc;
}

int32_t aiph_ossl_chacha20_poly1305_open(
    const uint8_t *key_ptr,
    size_t key_len,
    const uint8_t *nonce_ptr,
    size_t nonce_len,
    const uint8_t *aad_ptr,
    size_t aad_len,
    const uint8_t *ct_and_tag_ptr,
    size_t ct_and_tag_len,
    uint8_t *out_ptr,
    size_t out_len,
    size_t *written_out
) {
    if (key_ptr == NULL || key_len != 32 || nonce_ptr == NULL || nonce_len != 12) {
        return -1;
    }
    if (ct_and_tag_ptr == NULL || ct_and_tag_len < 16 || written_out == NULL) {
        return -1;
    }
    size_t ct_len = ct_and_tag_len - 16;
    if ((ct_len > 0 && out_ptr == NULL) || out_len < ct_len) {
        return -1;
    }
    if (ct_len > (size_t)INT32_MAX || aad_len > (size_t)INT32_MAX) {
        return -1;
    }
    EVP_CIPHER_CTX *ctx = EVP_CIPHER_CTX_new();
    if (ctx == NULL) {
        return -2;
    }
    int rc = -3;
    int len = 0;
    int total = 0;
    uint8_t tag[16];
    memcpy(tag, ct_and_tag_ptr + ct_len, 16);

    if (EVP_DecryptInit_ex(ctx, EVP_chacha20_poly1305(), NULL, NULL, NULL) != 1) {
        goto cleanup;
    }
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_AEAD_SET_IVLEN, 12, NULL) != 1) {
        goto cleanup;
    }
    if (EVP_DecryptInit_ex(ctx, NULL, NULL, key_ptr, nonce_ptr) != 1) {
        goto cleanup;
    }
    if (aad_len > 0) {
        if (EVP_DecryptUpdate(ctx, NULL, &len, aad_ptr, (int)aad_len) != 1) {
            goto cleanup;
        }
    }
    if (ct_len > 0) {
        if (EVP_DecryptUpdate(ctx, out_ptr, &len, ct_and_tag_ptr, (int)ct_len) != 1) {
            goto cleanup;
        }
        total += len;
    }
    if (EVP_CIPHER_CTX_ctrl(ctx, EVP_CTRL_AEAD_SET_TAG, 16, tag) != 1) {
        goto cleanup;
    }
    if (EVP_DecryptFinal_ex(ctx, out_ptr + total, &len) != 1) {
        rc = -4; /* authentication failure */
        goto cleanup;
    }
    total += len;
    *written_out = (size_t)total;
    rc = 0;
cleanup:
    OPENSSL_cleanse(tag, sizeof(tag));
    EVP_CIPHER_CTX_free(ctx);
    return rc;
}

int32_t aiph_ossl_x25519_keygen(
    uint8_t *priv_out,
    size_t priv_len,
    uint8_t *pub_out,
    size_t pub_len
) {
    if (priv_out == NULL || priv_len < 32 || pub_out == NULL || pub_len < 32) {
        return -1;
    }
    EVP_PKEY_CTX *pctx = EVP_PKEY_CTX_new_id(EVP_PKEY_X25519, NULL);
    if (pctx == NULL) {
        return -2;
    }
    EVP_PKEY *pkey = NULL;
    int rc = -3;
    if (EVP_PKEY_keygen_init(pctx) != 1 || EVP_PKEY_keygen(pctx, &pkey) != 1) {
        goto cleanup;
    }
    size_t got_priv = 32;
    size_t got_pub = 32;
    if (EVP_PKEY_get_raw_private_key(pkey, priv_out, &got_priv) != 1 || got_priv != 32) {
        goto cleanup;
    }
    if (EVP_PKEY_get_raw_public_key(pkey, pub_out, &got_pub) != 1 || got_pub != 32) {
        goto cleanup;
    }
    rc = 0;
cleanup:
    EVP_PKEY_free(pkey);
    EVP_PKEY_CTX_free(pctx);
    return rc;
}

int32_t aiph_ossl_x25519_derive(
    const uint8_t *priv_ptr,
    size_t priv_len,
    const uint8_t *peer_pub_ptr,
    size_t peer_pub_len,
    uint8_t *secret_out,
    size_t secret_len
) {
    if (priv_ptr == NULL || priv_len != 32 || peer_pub_ptr == NULL || peer_pub_len != 32 ||
        secret_out == NULL || secret_len < 32) {
        return -1;
    }
    EVP_PKEY *priv = EVP_PKEY_new_raw_private_key(EVP_PKEY_X25519, NULL, priv_ptr, 32);
    EVP_PKEY *peer = EVP_PKEY_new_raw_public_key(EVP_PKEY_X25519, NULL, peer_pub_ptr, 32);
    EVP_PKEY_CTX *dctx = NULL;
    int rc = -2;
    if (priv == NULL || peer == NULL) {
        goto cleanup;
    }
    dctx = EVP_PKEY_CTX_new(priv, NULL);
    if (dctx == NULL) {
        goto cleanup;
    }
    size_t out_sz = 32;
    if (EVP_PKEY_derive_init(dctx) != 1 ||
        EVP_PKEY_derive_set_peer(dctx, peer) != 1 ||
        EVP_PKEY_derive(dctx, secret_out, &out_sz) != 1 ||
        out_sz != 32) {
        rc = -3;
        goto cleanup;
    }
    rc = 0;
cleanup:
    EVP_PKEY_CTX_free(dctx);
    EVP_PKEY_free(peer);
    EVP_PKEY_free(priv);
    return rc;
}

int32_t aiph_ossl_ed25519_keygen(
    uint8_t *priv_out,
    size_t priv_len,
    uint8_t *pub_out,
    size_t pub_len
) {
    if (priv_out == NULL || priv_len < 32 || pub_out == NULL || pub_len < 32) {
        return -1;
    }
    EVP_PKEY_CTX *pctx = EVP_PKEY_CTX_new_id(EVP_PKEY_ED25519, NULL);
    if (pctx == NULL) {
        return -2;
    }
    EVP_PKEY *pkey = NULL;
    int rc = -3;
    if (EVP_PKEY_keygen_init(pctx) != 1 || EVP_PKEY_keygen(pctx, &pkey) != 1) {
        goto cleanup;
    }
    size_t got_priv = 32;
    size_t got_pub = 32;
    if (EVP_PKEY_get_raw_private_key(pkey, priv_out, &got_priv) != 1 || got_priv != 32) {
        goto cleanup;
    }
    if (EVP_PKEY_get_raw_public_key(pkey, pub_out, &got_pub) != 1 || got_pub != 32) {
        goto cleanup;
    }
    rc = 0;
cleanup:
    EVP_PKEY_free(pkey);
    EVP_PKEY_CTX_free(pctx);
    return rc;
}

int32_t aiph_ossl_ed25519_sign(
    const uint8_t *priv_ptr,
    size_t priv_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    uint8_t *sig_out,
    size_t sig_len
) {
    if (priv_ptr == NULL || priv_len != 32 || sig_out == NULL || sig_len < 64) {
        return -1;
    }
    if (msg_len > 0 && msg_ptr == NULL) {
        return -1;
    }
    EVP_PKEY *pkey = EVP_PKEY_new_raw_private_key(EVP_PKEY_ED25519, NULL, priv_ptr, 32);
    if (pkey == NULL) {
        return -2;
    }
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    int rc = -3;
    if (mctx == NULL) {
        goto cleanup;
    }
    size_t out_sz = 64;
    if (EVP_DigestSignInit(mctx, NULL, NULL, NULL, pkey) != 1 ||
        EVP_DigestSign(mctx, sig_out, &out_sz, msg_ptr ? msg_ptr : (const uint8_t *)"", msg_len) != 1 ||
        out_sz != 64) {
        goto cleanup;
    }
    rc = 0;
cleanup:
    EVP_MD_CTX_free(mctx);
    EVP_PKEY_free(pkey);
    return rc;
}

int32_t aiph_ossl_ed25519_verify(
    const uint8_t *pub_ptr,
    size_t pub_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    const uint8_t *sig_ptr,
    size_t sig_len
) {
    if (pub_ptr == NULL || pub_len != 32 || sig_ptr == NULL || sig_len != 64) {
        return -1;
    }
    if (msg_len > 0 && msg_ptr == NULL) {
        return -1;
    }
    EVP_PKEY *pkey = EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, NULL, pub_ptr, 32);
    if (pkey == NULL) {
        return -2;
    }
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    int rc = -3;
    if (mctx == NULL) {
        goto cleanup;
    }
    if (EVP_DigestVerifyInit(mctx, NULL, NULL, NULL, pkey) != 1) {
        goto cleanup;
    }
    int v = EVP_DigestVerify(mctx, sig_ptr, 64, msg_ptr ? msg_ptr : (const uint8_t *)"", msg_len);
    rc = (v == 1) ? 0 : -4;
cleanup:
    EVP_MD_CTX_free(mctx);
    EVP_PKEY_free(pkey);
    return rc;
}

int32_t aiph_ossl_p256_verify_raw(
    const uint8_t *pubkey_uncompressed_65,
    size_t pubkey_len,
    const uint8_t *msg_ptr,
    size_t msg_len,
    const uint8_t *der_sig_ptr,
    size_t der_sig_len
) {
    if (pubkey_uncompressed_65 == NULL || pubkey_len != 65 || pubkey_uncompressed_65[0] != 0x04 ||
        der_sig_ptr == NULL || der_sig_len == 0) {
        return -1;
    }
    OSSL_PARAM_BLD *bld = OSSL_PARAM_BLD_new();
    OSSL_PARAM *params = NULL;
    EVP_PKEY_CTX *pctx = NULL;
    EVP_PKEY *pkey = NULL;
    EVP_MD_CTX *mctx = NULL;
    int rc = -2;

    if (bld == NULL) {
        goto cleanup;
    }
    if (OSSL_PARAM_BLD_push_utf8_string(bld, OSSL_PKEY_PARAM_GROUP_NAME, "prime256v1", 0) != 1 ||
        OSSL_PARAM_BLD_push_octet_string(bld, OSSL_PKEY_PARAM_PUB_KEY, pubkey_uncompressed_65, 65) != 1) {
        goto cleanup;
    }
    params = OSSL_PARAM_BLD_to_param(bld);
    if (params == NULL) {
        goto cleanup;
    }
    pctx = EVP_PKEY_CTX_new_from_name(NULL, "EC", NULL);
    if (pctx == NULL || EVP_PKEY_fromdata_init(pctx) != 1 ||
        EVP_PKEY_fromdata(pctx, &pkey, EVP_PKEY_PUBLIC_KEY, params) != 1) {
        goto cleanup;
    }
    mctx = EVP_MD_CTX_new();
    if (mctx == NULL) {
        goto cleanup;
    }
    if (EVP_DigestVerifyInit(mctx, NULL, EVP_sha256(), NULL, pkey) != 1) {
        goto cleanup;
    }
    int v = EVP_DigestVerify(mctx, der_sig_ptr, der_sig_len, msg_ptr, msg_len);
    rc = (v == 1) ? 0 : -4;
cleanup:
    EVP_MD_CTX_free(mctx);
    EVP_PKEY_free(pkey);
    EVP_PKEY_CTX_free(pctx);
    OSSL_PARAM_free(params);
    OSSL_PARAM_BLD_free(bld);
    return rc;
}

/* ============================================================================
 * SRP-6a 3072-bit SHA-512 (RFC 5054 G_3072, g=5) for Apple RemotePairing
 * Backed strictly by OpenSSL BIGNUM + EVP_sha512() + CRYPTO_memcmp.
 * ============================================================================ */
static const uint8_t SRP3072_N[384] = {
    0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xC9, 0x0F, 0xDA, 0xA2, 0x21, 0x68, 0xC2, 0x34,
    0xC4, 0xC6, 0x62, 0x8B, 0x80, 0xDC, 0x1C, 0xD1, 0x29, 0x02, 0x4E, 0x08, 0x8A, 0x67, 0xCC, 0x74,
    0x02, 0x0B, 0xBE, 0xA6, 0x3B, 0x13, 0x9B, 0x22, 0x51, 0x4A, 0x08, 0x79, 0x8E, 0x34, 0x04, 0xDD,
    0xEF, 0x95, 0x19, 0xB3, 0xCD, 0x3A, 0x43, 0x1B, 0x30, 0x2B, 0x0A, 0x6D, 0xF2, 0x5F, 0x14, 0x37,
    0x4F, 0xE1, 0x35, 0x6D, 0x6D, 0x51, 0xC2, 0x45, 0xE4, 0x85, 0xB5, 0x76, 0x62, 0x5E, 0x7E, 0xC6,
    0xF4, 0x4C, 0x42, 0xE9, 0xA6, 0x37, 0xED, 0x6B, 0x0B, 0xFF, 0x5C, 0xB6, 0xF4, 0x06, 0xB7, 0xED,
    0xEE, 0x38, 0x6B, 0xFB, 0x5A, 0x89, 0x9F, 0xA5, 0xAE, 0x9F, 0x24, 0x11, 0x7C, 0x4B, 0x1F, 0xE6,
    0x49, 0x28, 0x66, 0x51, 0xEC, 0xE4, 0x5B, 0x3D, 0xC2, 0x00, 0x7C, 0xB8, 0xA1, 0x63, 0xBF, 0x05,
    0x98, 0xDA, 0x48, 0x36, 0x1C, 0x55, 0xD3, 0x9A, 0x69, 0x16, 0x3F, 0xA8, 0xFD, 0x24, 0xCF, 0x5F,
    0x83, 0x65, 0x5D, 0x23, 0xDC, 0xA3, 0xAD, 0x96, 0x1C, 0x62, 0xF3, 0x56, 0x20, 0x85, 0x52, 0xBB,
    0x9E, 0xD5, 0x29, 0x07, 0x70, 0x96, 0x96, 0x6D, 0x67, 0x0C, 0x35, 0x4E, 0x4A, 0xBC, 0x98, 0x04,
    0xF1, 0x74, 0x6C, 0x08, 0xCA, 0x18, 0x21, 0x7C, 0x32, 0x90, 0x5E, 0x46, 0x2E, 0x36, 0xCE, 0x3B,
    0xE3, 0x9E, 0x77, 0x2C, 0x18, 0x0E, 0x86, 0x03, 0x9B, 0x27, 0x83, 0xA2, 0xEC, 0x07, 0xA2, 0x8F,
    0xB5, 0xC5, 0x5D, 0xF0, 0x6F, 0x4C, 0x52, 0xC9, 0xDE, 0x2B, 0xCB, 0xF6, 0x95, 0x58, 0x17, 0x18,
    0x39, 0x95, 0x49, 0x7C, 0xEA, 0x95, 0x6A, 0xE5, 0x15, 0xD2, 0x26, 0x18, 0x98, 0xFA, 0x05, 0x10,
    0x15, 0x72, 0x8E, 0x5A, 0x8A, 0xAA, 0xC4, 0x2D, 0xAD, 0x33, 0x17, 0x0D, 0x04, 0x50, 0x7A, 0x33,
    0xA8, 0x55, 0x21, 0xAB, 0xDF, 0x1C, 0xBA, 0x64, 0xEC, 0xFB, 0x85, 0x04, 0x58, 0xDB, 0xEF, 0x0A,
    0x8A, 0xEA, 0x71, 0x57, 0x5D, 0x06, 0x0C, 0x7D, 0xB3, 0x97, 0x0F, 0x85, 0xA6, 0xE1, 0xE4, 0xC7,
    0xAB, 0xF5, 0xAE, 0x8C, 0xDB, 0x09, 0x33, 0xD7, 0x1E, 0x8C, 0x94, 0xE0, 0x4A, 0x25, 0x61, 0x9D,
    0xCE, 0xE3, 0xD2, 0x26, 0x1A, 0xD2, 0xEE, 0x6B, 0xF1, 0x2F, 0xFA, 0x06, 0xD9, 0x8A, 0x08, 0x64,
    0xD8, 0x76, 0x02, 0x73, 0x3E, 0xC8, 0x6A, 0x64, 0x52, 0x1F, 0x2B, 0x18, 0x17, 0x7B, 0x20, 0x0C,
    0xBB, 0xE1, 0x17, 0x57, 0x7A, 0x61, 0x5D, 0x6C, 0x77, 0x09, 0x88, 0xC0, 0xBA, 0xD9, 0x46, 0xE2,
    0x08, 0xE2, 0x4F, 0xA0, 0x74, 0xE5, 0xAB, 0x31, 0x43, 0xDB, 0x5B, 0xFC, 0xE0, 0xFD, 0x10, 0x8E,
    0x4B, 0x82, 0xD1, 0x20, 0xA9, 0x3A, 0xD2, 0xCA, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
};

static int srp_sha512_k(uint8_t k_out[64]) {
    uint8_t g_pad[384];
    memset(g_pad, 0, sizeof(g_pad));
    g_pad[383] = 5u;
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return 0;
    unsigned int md_len = 0;
    int ok = EVP_DigestInit_ex(ctx, EVP_sha512(), NULL) == 1 &&
             EVP_DigestUpdate(ctx, SRP3072_N, 384) == 1 &&
             EVP_DigestUpdate(ctx, g_pad, 384) == 1 &&
             EVP_DigestFinal_ex(ctx, k_out, &md_len) == 1 && md_len == 64;
    EVP_MD_CTX_free(ctx);
    return ok;
}

static int srp_compute_x_bn(
    const uint8_t *user, size_t user_len,
    const uint8_t *pass, size_t pass_len,
    const uint8_t *salt, size_t salt_len,
    BIGNUM **x_out
) {
    uint8_t id_hash[64];
    uint8_t x_hash[64];
    unsigned int md_len = 0;
    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return 0;
    int ok = EVP_DigestInit_ex(ctx, EVP_sha512(), NULL) == 1 &&
             EVP_DigestUpdate(ctx, user, user_len) == 1 &&
             EVP_DigestUpdate(ctx, ":", 1) == 1 &&
             EVP_DigestUpdate(ctx, pass, pass_len) == 1 &&
             EVP_DigestFinal_ex(ctx, id_hash, &md_len) == 1 && md_len == 64;
    if (ok) {
        ok = EVP_DigestInit_ex(ctx, EVP_sha512(), NULL) == 1 &&
             EVP_DigestUpdate(ctx, salt, salt_len) == 1 &&
             EVP_DigestUpdate(ctx, id_hash, 64) == 1 &&
             EVP_DigestFinal_ex(ctx, x_hash, &md_len) == 1 && md_len == 64;
    }
    EVP_MD_CTX_free(ctx);
    OPENSSL_cleanse(id_hash, sizeof(id_hash));
    if (!ok) {
        OPENSSL_cleanse(x_hash, sizeof(x_hash));
        return 0;
    }
    *x_out = BN_bin2bn(x_hash, 64, NULL);
    OPENSSL_cleanse(x_hash, sizeof(x_hash));
    return *x_out != NULL;
}

static int srp_compute_m1_m2(
    const uint8_t *a_be, size_t a_len,
    const uint8_t *b_be, size_t b_len,
    const uint8_t key[64],
    const uint8_t *user, size_t user_len,
    const uint8_t *salt, size_t salt_len,
    uint8_t m1_out[64],
    uint8_t m2_out[64]
) {
    uint8_t h_n[64], h_g[64], h_ng[64], h_u[64];
    uint8_t g_byte = 5u;
    uint8_t a_pad[384], b_pad[384];
    unsigned int md_len = 0;
    if (a_len > 384 || b_len > 384) return 0;
    memset(a_pad, 0, 384);
    memset(b_pad, 0, 384);
    memcpy(a_pad + (384 - a_len), a_be, a_len);
    memcpy(b_pad + (384 - b_len), b_be, b_len);

    if (EVP_Digest(SRP3072_N, 384, h_n, &md_len, EVP_sha512(), NULL) != 1 ||
        EVP_Digest(&g_byte, 1, h_g, &md_len, EVP_sha512(), NULL) != 1 ||
        EVP_Digest(user, user_len, h_u, &md_len, EVP_sha512(), NULL) != 1) {
        return 0;
    }
    for (size_t i = 0; i < 64; i++) {
        h_ng[i] = (uint8_t)(h_n[i] ^ h_g[i]);
    }

    EVP_MD_CTX *ctx = EVP_MD_CTX_new();
    if (!ctx) return 0;
    int ok = EVP_DigestInit_ex(ctx, EVP_sha512(), NULL) == 1 &&
             EVP_DigestUpdate(ctx, h_ng, 64) == 1 &&
             EVP_DigestUpdate(ctx, h_u, 64) == 1 &&
             EVP_DigestUpdate(ctx, salt, salt_len) == 1 &&
             EVP_DigestUpdate(ctx, a_pad, 384) == 1 &&
             EVP_DigestUpdate(ctx, b_pad, 384) == 1 &&
             EVP_DigestUpdate(ctx, key, 64) == 1 &&
             EVP_DigestFinal_ex(ctx, m1_out, &md_len) == 1 && md_len == 64;
    if (ok) {
        ok = EVP_DigestInit_ex(ctx, EVP_sha512(), NULL) == 1 &&
             EVP_DigestUpdate(ctx, a_be, a_len) == 1 &&
             EVP_DigestUpdate(ctx, m1_out, 64) == 1 &&
             EVP_DigestUpdate(ctx, key, 64) == 1 &&
             EVP_DigestFinal_ex(ctx, m2_out, &md_len) == 1 && md_len == 64;
    }
    EVP_MD_CTX_free(ctx);
    return ok;
}

int32_t aiph_ossl_srp3072_client_public(
    const uint8_t *a_priv,
    size_t a_priv_len,
    uint8_t *a_pub_out,
    size_t a_pub_cap,
    size_t *a_pub_len_out
) {
    if (a_priv == NULL || a_priv_len == 0 || a_pub_out == NULL || a_pub_cap < 384 || a_pub_len_out == NULL) {
        return -1;
    }
    BN_CTX *bn_ctx = BN_CTX_new();
    BIGNUM *N = BN_bin2bn(SRP3072_N, 384, NULL);
    BIGNUM *g = BN_new();
    BIGNUM *a = BN_bin2bn(a_priv, (int)a_priv_len, NULL);
    BIGNUM *A = BN_new();
    int rc = -2;
    if (!bn_ctx || !N || !g || !a || !A) goto cleanup;
    if (BN_set_word(g, 5) != 1) goto cleanup;
    if (BN_mod_exp(A, g, a, N, bn_ctx) != 1) goto cleanup;
    int nbytes = BN_bn2bin(A, a_pub_out);
    if (nbytes <= 0) goto cleanup;
    *a_pub_len_out = (size_t)nbytes;
    rc = 0;
cleanup:
    BN_clear_free(A);
    BN_clear_free(a);
    BN_free(g);
    BN_free(N);
    BN_CTX_free(bn_ctx);
    return rc;
}

/* Compute client SRP-6a session key K (64B), client proof M1 (64B), and expected M2 (64B). */
int32_t aiph_ossl_srp3072_client_process(
    const uint8_t *a_priv, size_t a_priv_len,
    const uint8_t *user, size_t user_len,
    const uint8_t *pass, size_t pass_len,
    const uint8_t *salt, size_t salt_len,
    const uint8_t *b_pub, size_t b_pub_len,
    uint8_t *key_out, size_t key_len,
    uint8_t *m1_out, size_t m1_len,
    uint8_t *m2_out, size_t m2_len
) {
    if (!a_priv || a_priv_len == 0 || !user || !pass || !salt || !b_pub || b_pub_len == 0 ||
        !key_out || key_len < 64 || !m1_out || m1_len < 64 || !m2_out || m2_len < 64) {
        return -1;
    }
    BN_CTX *bn_ctx = BN_CTX_new();
    BIGNUM *N = BN_bin2bn(SRP3072_N, 384, NULL);
    BIGNUM *g = BN_new();
    BIGNUM *a = BN_bin2bn(a_priv, (int)a_priv_len, NULL);
    BIGNUM *A = BN_new();
    BIGNUM *B = BN_bin2bn(b_pub, (int)b_pub_len, NULL);
    BIGNUM *rem = BN_new();
    BIGNUM *x = NULL;
    BIGNUM *k_bn = NULL;
    BIGNUM *u_bn = NULL;
    BIGNUM *gx = BN_new();
    BIGNUM *kgx = BN_new();
    BIGNUM *base = BN_new();
    BIGNUM *ux = BN_new();
    BIGNUM *exp = BN_new();
    BIGNUM *S = BN_new();
    int rc = -2;

    if (!bn_ctx || !N || !g || !a || !A || !B || !rem || !gx || !kgx || !base || !ux || !exp || !S) {
        goto cleanup;
    }
    if (BN_set_word(g, 5) != 1) goto cleanup;

    /* Safeguard: B % N != 0 */
    if (BN_mod(rem, B, N, bn_ctx) != 1 || BN_is_zero(rem)) {
        rc = -4;
        goto cleanup;
    }
    if (BN_mod_exp(A, g, a, N, bn_ctx) != 1) goto cleanup;

    uint8_t a_be[384], b_be[384];
    int a_be_len = BN_bn2bin(A, a_be);
    int b_be_len = BN_bn2bin(B, b_be);
    if (a_be_len <= 0 || b_be_len <= 0) goto cleanup;

    /* u = SHA512(a_be || b_be) */
    uint8_t u_hash[64];
    unsigned int md_len = 0;
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (!mctx) goto cleanup;
    int u_ok = EVP_DigestInit_ex(mctx, EVP_sha512(), NULL) == 1 &&
               EVP_DigestUpdate(mctx, a_be, (size_t)a_be_len) == 1 &&
               EVP_DigestUpdate(mctx, b_be, (size_t)b_be_len) == 1 &&
               EVP_DigestFinal_ex(mctx, u_hash, &md_len) == 1 && md_len == 64;
    EVP_MD_CTX_free(mctx);
    if (!u_ok) goto cleanup;
    u_bn = BN_bin2bn(u_hash, 64, NULL);
    if (!u_bn || BN_is_zero(u_bn)) { rc = -4; goto cleanup; }

    uint8_t k_hash[64];
    if (!srp_sha512_k(k_hash)) goto cleanup;
    k_bn = BN_bin2bn(k_hash, 64, NULL);
    if (!k_bn) goto cleanup;

    if (!srp_compute_x_bn(user, user_len, pass, pass_len, salt, salt_len, &x)) goto cleanup;

    /* base = (B - (k * g^x mod N)) mod N */
    if (BN_mod_exp(gx, g, x, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_mul(kgx, k_bn, gx, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_sub(base, B, kgx, N, bn_ctx) != 1) goto cleanup;

    /* exp = a + u * x */
    if (BN_mul(ux, u_bn, x, bn_ctx) != 1) goto cleanup;
    if (BN_add(exp, ux, a) != 1) goto cleanup;

    /* S = base^exp mod N; K = SHA512(S_be) */
    if (BN_mod_exp(S, base, exp, N, bn_ctx) != 1) goto cleanup;
    uint8_t s_be[384];
    int s_be_len = BN_bn2bin(S, s_be);
    if (s_be_len <= 0) goto cleanup;
    if (EVP_Digest(s_be, (size_t)s_be_len, key_out, &md_len, EVP_sha512(), NULL) != 1 || md_len != 64) {
        OPENSSL_cleanse(s_be, sizeof(s_be));
        goto cleanup;
    }
    OPENSSL_cleanse(s_be, sizeof(s_be));

    if (!srp_compute_m1_m2(a_be, (size_t)a_be_len, b_be, (size_t)b_be_len, key_out,
                           user, user_len, salt, salt_len, m1_out, m2_out)) {
        goto cleanup;
    }
    rc = 0;
cleanup:
    BN_clear_free(S);
    BN_clear_free(exp);
    BN_clear_free(ux);
    BN_clear_free(base);
    BN_clear_free(kgx);
    BN_clear_free(gx);
    BN_clear_free(u_bn);
    BN_clear_free(k_bn);
    BN_clear_free(x);
    BN_free(rem);
    BN_clear_free(B);
    BN_clear_free(A);
    BN_clear_free(a);
    BN_free(g);
    BN_free(N);
    BN_CTX_free(bn_ctx);
    return rc;
}

/* Server-side SRP-6a 3072-bit helper (generates B, verifies client M1 in constant time,
 * outputs session key K and server proof M2) for real client-vs-server testing. */
int32_t aiph_ossl_srp3072_server_public(
    const uint8_t *b_priv, size_t b_priv_len,
    const uint8_t *user, size_t user_len,
    const uint8_t *pass, size_t pass_len,
    const uint8_t *salt, size_t salt_len,
    uint8_t *b_pub_out, size_t b_pub_cap,
    size_t *b_pub_len_out
) {
    if (!b_priv || b_priv_len == 0 || !user || !pass || !salt || !b_pub_out || b_pub_cap < 384 || !b_pub_len_out) {
        return -1;
    }
    BN_CTX *bn_ctx = BN_CTX_new();
    BIGNUM *N = BN_bin2bn(SRP3072_N, 384, NULL);
    BIGNUM *g = BN_new();
    BIGNUM *b = BN_bin2bn(b_priv, (int)b_priv_len, NULL);
    BIGNUM *x = NULL;
    BIGNUM *v = BN_new();
    BIGNUM *k_bn = NULL;
    BIGNUM *kv = BN_new();
    BIGNUM *gb = BN_new();
    BIGNUM *B = BN_new();
    int rc = -2;
    if (!bn_ctx || !N || !g || !b || !v || !kv || !gb || !B) goto cleanup;
    if (BN_set_word(g, 5) != 1) goto cleanup;
    uint8_t k_hash[64];
    if (!srp_sha512_k(k_hash)) goto cleanup;
    k_bn = BN_bin2bn(k_hash, 64, NULL);
    if (!k_bn) goto cleanup;
    if (!srp_compute_x_bn(user, user_len, pass, pass_len, salt, salt_len, &x)) goto cleanup;
    if (BN_mod_exp(v, g, x, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_mul(kv, k_bn, v, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_exp(gb, g, b, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_add(B, kv, gb, N, bn_ctx) != 1) goto cleanup;
    int nbytes = BN_bn2bin(B, b_pub_out);
    if (nbytes <= 0) goto cleanup;
    *b_pub_len_out = (size_t)nbytes;
    rc = 0;
cleanup:
    BN_clear_free(B);
    BN_clear_free(gb);
    BN_clear_free(kv);
    BN_clear_free(k_bn);
    BN_clear_free(v);
    BN_clear_free(x);
    BN_clear_free(b);
    BN_free(g);
    BN_free(N);
    BN_CTX_free(bn_ctx);
    return rc;
}

int32_t aiph_ossl_srp3072_server_verify(
    const uint8_t *b_priv, size_t b_priv_len,
    const uint8_t *user, size_t user_len,
    const uint8_t *pass, size_t pass_len,
    const uint8_t *salt, size_t salt_len,
    const uint8_t *a_pub, size_t a_pub_len,
    const uint8_t *client_m1, size_t client_m1_len,
    uint8_t *key_out, size_t key_len,
    uint8_t *m2_out, size_t m2_len
) {
    if (!b_priv || b_priv_len == 0 || !user || !pass || !salt || !a_pub || a_pub_len == 0 ||
        !client_m1 || client_m1_len != 64 || !key_out || key_len < 64 || !m2_out || m2_len < 64) {
        return -1;
    }
    uint8_t b_be[384];
    size_t b_be_len = 0;
    if (aiph_ossl_srp3072_server_public(b_priv, b_priv_len, user, user_len, pass, pass_len, salt, salt_len,
                                        b_be, sizeof(b_be), &b_be_len) != 0) {
        return -2;
    }
    BN_CTX *bn_ctx = BN_CTX_new();
    BIGNUM *N = BN_bin2bn(SRP3072_N, 384, NULL);
    BIGNUM *g = BN_new();
    BIGNUM *b = BN_bin2bn(b_priv, (int)b_priv_len, NULL);
    BIGNUM *A = BN_bin2bn(a_pub, (int)a_pub_len, NULL);
    BIGNUM *rem = BN_new();
    BIGNUM *x = NULL;
    BIGNUM *v = BN_new();
    BIGNUM *u_bn = NULL;
    BIGNUM *vu = BN_new();
    BIGNUM *avu = BN_new();
    BIGNUM *S = BN_new();
    int rc = -2;

    if (!bn_ctx || !N || !g || !b || !A || !rem || !v || !vu || !avu || !S) goto cleanup;
    if (BN_set_word(g, 5) != 1) goto cleanup;
    if (BN_mod(rem, A, N, bn_ctx) != 1 || BN_is_zero(rem)) { rc = -4; goto cleanup; }

    uint8_t a_be[384];
    int a_be_len = BN_bn2bin(A, a_be);
    if (a_be_len <= 0) goto cleanup;

    uint8_t u_hash[64];
    unsigned int md_len = 0;
    EVP_MD_CTX *mctx = EVP_MD_CTX_new();
    if (!mctx) goto cleanup;
    int u_ok = EVP_DigestInit_ex(mctx, EVP_sha512(), NULL) == 1 &&
               EVP_DigestUpdate(mctx, a_be, (size_t)a_be_len) == 1 &&
               EVP_DigestUpdate(mctx, b_be, b_be_len) == 1 &&
               EVP_DigestFinal_ex(mctx, u_hash, &md_len) == 1 && md_len == 64;
    EVP_MD_CTX_free(mctx);
    if (!u_ok) goto cleanup;
    u_bn = BN_bin2bn(u_hash, 64, NULL);
    if (!u_bn || BN_is_zero(u_bn)) { rc = -4; goto cleanup; }

    if (!srp_compute_x_bn(user, user_len, pass, pass_len, salt, salt_len, &x)) goto cleanup;
    if (BN_mod_exp(v, g, x, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_exp(vu, v, u_bn, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_mul(avu, A, vu, N, bn_ctx) != 1) goto cleanup;
    if (BN_mod_exp(S, avu, b, N, bn_ctx) != 1) goto cleanup;

    uint8_t s_be[384];
    int s_be_len = BN_bn2bin(S, s_be);
    if (s_be_len <= 0) goto cleanup;
    if (EVP_Digest(s_be, (size_t)s_be_len, key_out, &md_len, EVP_sha512(), NULL) != 1 || md_len != 64) {
        OPENSSL_cleanse(s_be, sizeof(s_be));
        goto cleanup;
    }
    OPENSSL_cleanse(s_be, sizeof(s_be));

    uint8_t expected_m1[64];
    if (!srp_compute_m1_m2(a_be, (size_t)a_be_len, b_be, b_be_len, key_out,
                           user, user_len, salt, salt_len, expected_m1, m2_out)) {
        goto cleanup;
    }
    if (CRYPTO_memcmp(expected_m1, client_m1, 64) != 0) {
        OPENSSL_cleanse(key_out, 64);
        rc = -4;
        goto cleanup;
    }
    rc = 0;
cleanup:
    BN_clear_free(S);
    BN_clear_free(avu);
    BN_clear_free(vu);
    BN_clear_free(u_bn);
    BN_clear_free(v);
    BN_clear_free(x);
    BN_free(rem);
    BN_clear_free(A);
    BN_clear_free(b);
    BN_free(g);
    BN_free(N);
    BN_CTX_free(bn_ctx);
    return rc;
}

int32_t aiph_ossl_ct_eq(const uint8_t *a, size_t a_len, const uint8_t *b, size_t b_len) {
    if (a_len != b_len) {
        return 0;
    }
    if (a_len == 0) {
        return 1;
    }
    if (a == NULL || b == NULL) {
        return 0;
    }
    return CRYPTO_memcmp(a, b, a_len) == 0 ? 1 : 0;
}

/* ============================================================================
 * OpenSSL TLS 1.3 & TLS 1.2 PSK (CDTunnel) Memory BIO I/O
 * ============================================================================ */

typedef struct aiph_psk_box {
    uint8_t psk[128];
    size_t psk_len;
} aiph_psk_box_t;

static int g_psk_ex_idx = -1;

static int ensure_psk_ex_idx(void) {
    if (g_psk_ex_idx < 0) {
        g_psk_ex_idx = SSL_CTX_get_ex_new_index(0, NULL, NULL, NULL, NULL);
    }
    return g_psk_ex_idx;
}

static unsigned int psk_client_cb(
    SSL *ssl,
    const char *hint,
    char *identity,
    unsigned int max_identity_len,
    unsigned char *psk,
    unsigned int max_psk_len
) {
    (void)hint;
    if (identity != NULL && max_identity_len > 0) {
        identity[0] = '\0';
    }
    SSL_CTX *ctx = SSL_get_SSL_CTX(ssl);
    if (ctx == NULL || g_psk_ex_idx < 0) {
        return 0;
    }
    aiph_psk_box_t *box = (aiph_psk_box_t *)SSL_CTX_get_ex_data(ctx, g_psk_ex_idx);
    if (box == NULL || box->psk_len == 0 || box->psk_len > max_psk_len) {
        return 0;
    }
    memcpy(psk, box->psk, box->psk_len);
    return (unsigned int)box->psk_len;
}

static unsigned int psk_server_cb(
    SSL *ssl,
    const char *identity,
    unsigned char *psk,
    unsigned int max_psk_len
) {
    (void)identity;
    SSL_CTX *ctx = SSL_get_SSL_CTX(ssl);
    if (ctx == NULL || g_psk_ex_idx < 0) {
        return 0;
    }
    aiph_psk_box_t *box = (aiph_psk_box_t *)SSL_CTX_get_ex_data(ctx, g_psk_ex_idx);
    if (box == NULL || box->psk_len == 0 || box->psk_len > max_psk_len) {
        return 0;
    }
    memcpy(psk, box->psk, box->psk_len);
    return (unsigned int)box->psk_len;
}

static void *tls_psk_ctx_new_common(const uint8_t *psk_ptr, size_t psk_len, int is_server) {
    if (psk_ptr == NULL || psk_len == 0 || psk_len > 128) {
        return NULL;
    }
    int idx = ensure_psk_ex_idx();
    if (idx < 0) {
        return NULL;
    }
    SSL_CTX *ctx = SSL_CTX_new(is_server ? TLS_server_method() : TLS_client_method());
    if (ctx == NULL) {
        return NULL;
    }
    SSL_CTX_set_verify(ctx, SSL_VERIFY_NONE, NULL);
    if (SSL_CTX_set_min_proto_version(ctx, TLS1_2_VERSION) != 1 ||
        SSL_CTX_set_max_proto_version(ctx, TLS1_2_VERSION) != 1) {
        SSL_CTX_free(ctx);
        return NULL;
    }
    /* Match Apple CDTunnel TLS 1.2 PSK suites (prefer AES256-CBC-SHA384, fallback AES128-CBC-SHA). */
    if (SSL_CTX_set_cipher_list(
            ctx,
            "PSK-AES256-CBC-SHA384:PSK-AES128-CBC-SHA256:PSK-AES256-CBC-SHA:PSK-AES128-CBC-SHA:@SECLEVEL=0"
        ) != 1) {
        SSL_CTX_free(ctx);
        return NULL;
    }
    aiph_psk_box_t *box = (aiph_psk_box_t *)calloc(1, sizeof(aiph_psk_box_t));
    if (box == NULL) {
        SSL_CTX_free(ctx);
        return NULL;
    }
    memcpy(box->psk, psk_ptr, psk_len);
    box->psk_len = psk_len;
    SSL_CTX_set_ex_data(ctx, idx, box);
    if (is_server) {
        SSL_CTX_set_psk_server_callback(ctx, psk_server_cb);
    } else {
        SSL_CTX_set_psk_client_callback(ctx, psk_client_cb);
    }
    return (void *)ctx;
}

void *aiph_ossl_tls_psk_ctx_new_client(const uint8_t *psk_ptr, size_t psk_len) {
    return tls_psk_ctx_new_common(psk_ptr, psk_len, 0);
}

void *aiph_ossl_tls_psk_ctx_new_server(const uint8_t *psk_ptr, size_t psk_len) {
    return tls_psk_ctx_new_common(psk_ptr, psk_len, 1);
}

static int g_verify_ssl_ex_idx = -1;

static int get_verify_ssl_ex_idx(void) {
    if (g_verify_ssl_ex_idx < 0) {
        g_verify_ssl_ex_idx = SSL_get_ex_new_index(0, NULL, NULL, NULL, NULL);
    }
    return g_verify_ssl_ex_idx;
}

/* General TLS 1.3 client context: unconditionally enforces SSL_VERIFY_PEER,
 * system CA trust roots, and X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS.
 * (No SSL_VERIFY_NONE toggle exists on general TLS clients.) */
void *aiph_ossl_tls13_ctx_new_client(void) {
    SSL_CTX *ctx = SSL_CTX_new(TLS_client_method());
    if (ctx == NULL) {
        return NULL;
    }
    if (SSL_CTX_set_min_proto_version(ctx, TLS1_3_VERSION) != 1) {
        SSL_CTX_free(ctx);
        return NULL;
    }
    if (SSL_CTX_set_default_verify_paths(ctx) != 1) {
        SSL_CTX_free(ctx);
        return NULL;
    }
    SSL_CTX_set_verify(ctx, SSL_VERIFY_PEER, NULL);
    X509_VERIFY_PARAM *param = SSL_CTX_get0_param(ctx);
    if (param == NULL) {
        SSL_CTX_free(ctx);
        return NULL;
    }
    X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);
    return (void *)ctx;
}

void aiph_ossl_tls_ctx_free(void *ctx_ptr) {
    if (ctx_ptr == NULL) {
        return;
    }
    SSL_CTX *ctx = (SSL_CTX *)ctx_ptr;
    if (g_psk_ex_idx >= 0) {
        aiph_psk_box_t *box = (aiph_psk_box_t *)SSL_CTX_get_ex_data(ctx, g_psk_ex_idx);
        if (box != NULL) {
            OPENSSL_cleanse(box, sizeof(aiph_psk_box_t));
            free(box);
            SSL_CTX_set_ex_data(ctx, g_psk_ex_idx, NULL);
        }
    }
    SSL_CTX_free(ctx);
}

static void *tls_bio_new_common(void *ctx, int is_server) {
    if (ctx == NULL) {
        return NULL;
    }
    SSL *ssl = SSL_new((SSL_CTX *)ctx);
    if (ssl == NULL) {
        return NULL;
    }
    BIO *rbio = BIO_new(BIO_s_mem());
    BIO *wbio = BIO_new(BIO_s_mem());
    if (rbio == NULL || wbio == NULL) {
        BIO_free(rbio);
        BIO_free(wbio);
        SSL_free(ssl);
        return NULL;
    }
    SSL_set_bio(ssl, rbio, wbio);
    if (is_server) {
        SSL_set_accept_state(ssl);
    } else {
        SSL_set_connect_state(ssl);
    }
    return (void *)ssl;
}

/* Create a verified TLS client BIO with mandatory hostname/IP verification and SNI (non-IP). */
void *aiph_ossl_tls13_bio_new_client(
    void *ctx,
    const uint8_t *host_ptr,
    size_t host_len
) {
    if (ctx == NULL || host_ptr == NULL || host_len == 0 || host_len >= 256) {
        return NULL;
    }
    if (memchr(host_ptr, '\0', host_len) != NULL) {
        return NULL;
    }
    char host_buf[256];
    memcpy(host_buf, host_ptr, host_len);
    host_buf[host_len] = '\0';

    int v_idx = get_verify_ssl_ex_idx();
    if (v_idx < 0) {
        return NULL;
    }
    SSL *ssl = (SSL *)tls_bio_new_common(ctx, 0);
    if (ssl == NULL) {
        return NULL;
    }
    SSL_set_verify(ssl, SSL_VERIFY_PEER, NULL);
    X509_VERIFY_PARAM *param = SSL_get0_param(ssl);
    if (param == NULL) {
        SSL_free(ssl);
        return NULL;
    }
    X509_VERIFY_PARAM_set_hostflags(param, X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS);

    unsigned char ip_addr[16];
    int is_ip = (inet_pton(AF_INET, host_buf, ip_addr) == 1) ||
                (inet_pton(AF_INET6, host_buf, ip_addr) == 1);
    if (is_ip) {
        if (X509_VERIFY_PARAM_set1_ip_asc(param, host_buf) != 1) {
            SSL_free(ssl);
            return NULL;
        }
    } else {
        if (SSL_set_tlsext_host_name(ssl, host_buf) != 1) {
            SSL_free(ssl);
            return NULL;
        }
        if (X509_VERIFY_PARAM_set1_host(param, host_buf, host_len) != 1) {
            SSL_free(ssl);
            return NULL;
        }
    }
    SSL_set_ex_data(ssl, v_idx, (void *)(uintptr_t)1);
    return (void *)ssl;
}

void *aiph_ossl_tls_bio_new(void *ctx) {
    return tls_bio_new_common(ctx, 0);
}

void *aiph_ossl_tls_bio_new_server(void *ctx) {
    return tls_bio_new_common(ctx, 1);
}

void aiph_ossl_tls_bio_free(void *ssl) {
    if (ssl != NULL) {
        SSL_free((SSL *)ssl);
    }
}

int32_t aiph_ossl_tls_bio_is_ready(void *ssl) {
    if (ssl == NULL) {
        return 0;
    }
    return SSL_is_init_finished((SSL *)ssl) ? 1 : 0;
}

int32_t aiph_ossl_tls_bio_verify_peer_ok(void *ssl_ptr) {
    if (ssl_ptr == NULL) {
        return 0;
    }
    SSL *ssl = (SSL *)ssl_ptr;
    X509 *cert = SSL_get1_peer_certificate(ssl);
    if (cert == NULL) {
        return 0;
    }
    X509_free(cert);
    return SSL_get_verify_result(ssl) == X509_V_OK ? 1 : 0;
}

/* Returns: 1 = handshake complete (+ peer cert verified for TLS 1.3 clients),
 * 0 = want_read/want_write (pump BIOs), <0 = fatal TLS/verification error */
int32_t aiph_ossl_tls_bio_do_handshake(void *ssl_ptr) {
    if (ssl_ptr == NULL) {
        return -1;
    }
    SSL *ssl = (SSL *)ssl_ptr;
    int r = SSL_do_handshake(ssl);
    if (r == 1) {
        if (g_verify_ssl_ex_idx >= 0 && SSL_get_ex_data(ssl, g_verify_ssl_ex_idx) != NULL) {
            X509 *peer_cert = SSL_get1_peer_certificate(ssl);
            if (peer_cert == NULL) {
                return -3;
            }
            X509_free(peer_cert);
            if (SSL_get_verify_result(ssl) != X509_V_OK) {
                return -4;
            }
        }
        return 1;
    }
    int err = SSL_get_error(ssl, r);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        return 0;
    }
    return -2;
}

/* Feed raw ciphertext bytes received from network into OpenSSL's rbio. */
int32_t aiph_ossl_tls_bio_feed_net(void *ssl_ptr, const uint8_t *in_ptr, size_t in_len) {
    if (ssl_ptr == NULL || (in_len > 0 && in_ptr == NULL) || in_len > (size_t)INT32_MAX) {
        return -1;
    }
    if (in_len == 0) {
        return 0;
    }
    BIO *rbio = SSL_get_rbio((SSL *)ssl_ptr);
    if (rbio == NULL) {
        return -2;
    }
    int n = BIO_write(rbio, in_ptr, (int)in_len);
    return n > 0 ? 0 : -3;
}

/* Drain outbound TLS ciphertext bytes generated by OpenSSL from wbio. */
int32_t aiph_ossl_tls_bio_drain_net(
    void *ssl_ptr,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *written_out
) {
    if (ssl_ptr == NULL || out_ptr == NULL || written_out == NULL) {
        return -1;
    }
    *written_out = 0;
    BIO *wbio = SSL_get_wbio((SSL *)ssl_ptr);
    if (wbio == NULL) {
        return -2;
    }
    int pending = BIO_pending(wbio);
    if (pending <= 0) {
        return 0;
    }
    size_t want = (size_t)pending;
    if (want > out_cap) {
        want = out_cap;
    }
    int n = BIO_read(wbio, out_ptr, (int)want);
    if (n > 0) {
        *written_out = (size_t)n;
        return 0;
    }
    return 0;
}

/* Encrypt application plaintext into wbio via SSL_write. */
int32_t aiph_ossl_tls_bio_write_app(
    void *ssl_ptr,
    const uint8_t *in_ptr,
    size_t in_len,
    size_t *written_out
) {
    if (ssl_ptr == NULL || (in_len > 0 && in_ptr == NULL) || written_out == NULL || in_len > (size_t)INT32_MAX) {
        return -1;
    }
    *written_out = 0;
    if (in_len == 0) {
        return 0;
    }
    SSL *ssl = (SSL *)ssl_ptr;
    int n = SSL_write(ssl, in_ptr, (int)in_len);
    if (n > 0) {
        *written_out = (size_t)n;
        return 0;
    }
    int err = SSL_get_error(ssl, n);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        return 1;
    }
    return -2;
}

/* Decrypt application plaintext from rbio via SSL_read.
 * Returns 0 on data or empty WANT_READ (check *read_out), <0 on error/close. */
int32_t aiph_ossl_tls_bio_read_app(
    void *ssl_ptr,
    uint8_t *out_ptr,
    size_t out_cap,
    size_t *read_out
) {
    if (ssl_ptr == NULL || out_ptr == NULL || out_cap == 0 || read_out == NULL || out_cap > (size_t)INT32_MAX) {
        return -1;
    }
    *read_out = 0;
    SSL *ssl = (SSL *)ssl_ptr;
    int n = SSL_read(ssl, out_ptr, (int)out_cap);
    if (n > 0) {
        *read_out = (size_t)n;
        return 0;
    }
    int err = SSL_get_error(ssl, n);
    if (err == SSL_ERROR_WANT_READ || err == SSL_ERROR_WANT_WRITE) {
        return 0;
    }
    return -2;
}
