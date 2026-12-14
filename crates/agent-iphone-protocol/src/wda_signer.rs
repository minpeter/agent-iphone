//! Clean-room MIT pure-Rust iOS 17–26 WDA Mach-O / `.ipa` code signer and verifier.
//!
//! Built strictly from public specifications:
//! - Apple open-source XNU `cs_blobs.h` Mach-O `LC_CODE_SIGNATURE` format
//! - RFC 5652 (CMS `SignedData`) & RFC 5280 (X.509) & RFC 2986 (PKCS#10 CSR)
//!
//! Supports user-supplied certificates/keys/provisioning profiles (BYO signing) with optional
//! CA chain verification (`--apple-ca`) as well as explicit offline self-signed signing for
//! local verification/testing.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io::{Read, Write};
use std::num::NonZeroU32;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STD;
use chrono::Utc;
use const_oid::ObjectIdentifier;
use const_oid::db::rfc5912::SHA_256_WITH_RSA_ENCRYPTION;
use crc32fast::Hasher as Crc32Hasher;
use der::asn1::{BitString, OctetString};
use der::{Decode, Encode};
use flate2::read::DeflateDecoder;
use rsa::pkcs1::DecodeRsaPrivateKey;
use rsa::pkcs1v15::{Signature as RsaSignature, SigningKey, VerifyingKey};
use rsa::pkcs8::{DecodePrivateKey, EncodePrivateKey, LineEnding};
use rsa::rand_core::{CryptoRng, Error as RandError, RngCore};
use rsa::signature::{SignatureEncoding, Signer, Verifier};
use rsa::{RsaPrivateKey, RsaPublicKey};
use serde::{Deserialize, Serialize};
use sha1::Sha1;
use sha2::{Digest, Sha256, Sha384, Sha512};
use spki::{AlgorithmIdentifierOwned, DecodePublicKey, EncodePublicKey};
use uuid::Uuid;
use x509_cert::Certificate;
use x509_cert::name::Name;
use x509_cert::request::{CertReq, CertReqInfo, Version as CsrVersion};
use x509_cert::serial_number::SerialNumber;
use x509_cert::time::{Time, Validity};

use crate::app_package::pack_app_dir_to_ipa_bytes;
use crate::error::{ProtocolError, ProtocolResult};

// --- Mach-O & Apple XNU cs_blobs.h constants ---

/// 64-bit little-endian Mach-O magic (`MH_MAGIC_64`).
pub const MH_MAGIC_64: u32 = 0xfeed_facf;
/// Universal Fat Mach-O big-endian magic (`FAT_MAGIC`).
pub const FAT_MAGIC: u32 = 0xcafe_babe;
/// Universal Fat Mach-O swapped magic (`FAT_CIGAM`).
pub const FAT_CIGAM: u32 = 0xbeba_feca;
/// 64-bit segment load command (`LC_SEGMENT_64`).
pub const LC_SEGMENT_64: u32 = 0x19;
/// Embedded code signature linkedit data load command (`LC_CODE_SIGNATURE`).
pub const LC_CODE_SIGNATURE: u32 = 0x1d;
/// Mach-O `MH_EXECUTE` file type.
pub const MH_EXECUTE: u32 = 0x2;

/// `CSMAGIC_EMBEDDED_SIGNATURE` (`CS_SuperBlob`).
pub const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xfade_0cc0;
/// `CSMAGIC_CODEDIRECTORY` (`CS_CodeDirectory`).
pub const CSMAGIC_CODEDIRECTORY: u32 = 0xfade_0c02;
/// `CSMAGIC_REQUIREMENTS` (`CS_Requirements`).
pub const CSMAGIC_REQUIREMENTS: u32 = 0xfade_0c01;
/// `CSMAGIC_EMBEDDED_ENTITLEMENTS` (XML entitlements).
pub const CSMAGIC_EMBEDDED_ENTITLEMENTS: u32 = 0xfade_7171;
/// `CSMAGIC_EMBEDDED_DER_ENTITLEMENTS` (ASN.1 DER entitlements).
pub const CSMAGIC_EMBEDDED_DER_ENTITLEMENTS: u32 = 0xfade_7172;
/// `CSMAGIC_BLOBWRAPPER` (RFC 5652 CMS SignedData wrapper).
pub const CSMAGIC_BLOBWRAPPER: u32 = 0xfade_0b01;

/// `CSSLOT_CODEDIRECTORY`.
pub const CSSLOT_CODEDIRECTORY: u32 = 0;
/// `CSSLOT_INFOSLOT` (special slot `-1`: `Info.plist`).
pub const CSSLOT_INFOSLOT: u32 = 1;
/// `CSSLOT_REQUIREMENTS` (special slot `-2`: `CS_Requirements`).
pub const CSSLOT_REQUIREMENTS: u32 = 2;
/// `CSSLOT_RESOURCEDIR` (special slot `-3`: `_CodeSignature/CodeResources`).
pub const CSSLOT_RESOURCEDIR: u32 = 3;
/// `CSSLOT_ENTITLEMENTS` (special slot `-5`: XML Entitlements blob).
pub const CSSLOT_ENTITLEMENTS: u32 = 5;
/// `CSSLOT_DER_ENTITLEMENTS` (special slot `-7`: ASN.1 DER Entitlements blob).
pub const CSSLOT_DER_ENTITLEMENTS: u32 = 7;
/// `CSSLOT_SIGNATURESLOT` (CMS `SignedData` blob).
pub const CSSLOT_SIGNATURESLOT: u32 = 0x0001_0000;

/// CodeDirectory version `0x20400` (execseg support).
pub const CS_CODEDIRECTORY_VERSION: u32 = 0x0002_0400;
/// SHA-256 hash type constant in `CS_CodeDirectory`.
pub const CS_HASHTYPE_SHA256: u8 = 2;
/// SHA-256 digest length in bytes.
pub const CS_HASH_SIZE_SHA256: u8 = 32;
/// Code page size (4096 bytes, log2 = 12).
pub const CS_PAGE_SIZE: usize = 4096;
/// Log2 of [`CS_PAGE_SIZE`].
pub const CS_PAGE_SHIFT: u8 = 12;
/// `CS_EXECSEG_MAIN_BINARY`.
pub const CS_EXECSEG_MAIN_BINARY: u64 = 0x1;

const ZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_HEADER_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;

/// Packet-tunnel NetworkExtension point unsupported by free Apple Developer accounts.
pub const PACKET_TUNNEL_EXTENSION_POINT: &str = "com.apple.networkextension.packet-tunnel";

/// CSPRNG bridge over `aws_lc_rs::rand::fill` implementing `rsa::rand_core` traits.
#[derive(Debug, Default, Clone, Copy)]
struct AwsLcRng;

impl RngCore for AwsLcRng {
    fn next_u32(&mut self) -> u32 {
        let mut buf = [0u8; 4];
        self.fill_bytes(&mut buf);
        u32::from_le_bytes(buf)
    }

    fn next_u64(&mut self) -> u64 {
        let mut buf = [0u8; 8];
        self.fill_bytes(&mut buf);
        u64::from_le_bytes(buf)
    }

    fn fill_bytes(&mut self, dest: &mut [u8]) {
        if let Err(err) = self.try_fill_bytes(dest) {
            panic!("aws-lc-rs CSPRNG failure: {err}");
        }
    }

    fn try_fill_bytes(&mut self, dest: &mut [u8]) -> Result<(), RandError> {
        aws_lc_rs::rand::fill(dest)
            .map_err(|_| RandError::from(NonZeroU32::new(1).expect("non-zero")))
    }
}

impl CryptoRng for AwsLcRng {}

fn random_bytes<const N: usize>() -> ProtocolResult<[u8; N]> {
    let mut buf = [0u8; N];
    aws_lc_rs::rand::fill(&mut buf).map_err(|_| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: "CSPRNG random fill failed".to_owned(),
    })?;
    Ok(buf)
}

fn write_file_0600_atomic(path: &Path, bytes: &[u8]) -> ProtocolResult<()> {
    let parent = path.parent().ok_or_else(|| {
        ProtocolError::InvalidArgument(format!("path has no parent directory: {}", path.display()))
    })?;
    std::fs::create_dir_all(parent)?;
    let stem = path.file_name().and_then(|s| s.to_str()).unwrap_or("state");
    let tmp_path = parent.join(format!(
        ".{stem}.tmp.{}.{}",
        std::process::id(),
        Uuid::new_v4().simple()
    ));

    let write_res: ProtocolResult<()> = (|| {
        #[cfg(unix)]
        let mut file = {
            use std::os::unix::fs::OpenOptionsExt;
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .mode(0o600)
                .open(&tmp_path)?
        };
        #[cfg(not(unix))]
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;

        file.write_all(bytes)?;
        file.sync_all()?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    if let Err(err) = std::fs::rename(&tmp_path, path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}

fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let digest = Sha256::digest(data);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

fn sha1_bytes(data: &[u8]) -> [u8; 20] {
    let digest = Sha1::digest(data);
    let mut out = [0u8; 20];
    out.copy_from_slice(&digest);
    out
}

fn hex_lower(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Parsed fields extracted from an Apple `.mobileprovision` CMS SignedData profile.
#[derive(Debug, Clone, PartialEq)]
pub struct ProvisioningProfileInfo {
    pub uuid: String,
    pub name: String,
    pub team_identifier: Vec<String>,
    pub application_identifier_prefix: Vec<String>,
    pub expiration_date: Option<String>,
    pub provisioned_devices: Vec<String>,
    pub developer_certificates: Vec<Vec<u8>>,
    pub entitlements: plist::Dictionary,
}

/// Generate a fresh RSA-2048 private key using `aws-lc-rs` CSPRNG.
pub fn generate_rsa2048_keypair() -> ProtocolResult<RsaPrivateKey> {
    let mut rng = AwsLcRng;
    RsaPrivateKey::new(&mut rng, 2048).map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed to generate RSA-2048 private key: {e}"),
    })
}

/// Generate a DER-encoded PKCS#10 Certificate Signing Request (`CertificationRequest`) for
/// `common_name` signed with SHA-256 with RSA PKCS#1 v1.5.
pub fn generate_development_csr_der(
    key: &RsaPrivateKey,
    common_name: &str,
) -> ProtocolResult<Vec<u8>> {
    let cn = common_name.trim();
    if cn.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "CSR common_name must not be empty".to_owned(),
        ));
    }

    let subject: Name = format!("CN={cn}").parse().map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid CSR subject CN='{cn}': {e}"))
    })?;
    let pub_key = RsaPublicKey::from(key);
    let spki_doc = pub_key
        .to_public_key_der()
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding RSA public key SPKI: {e}"),
        })?;
    let public_key =
        spki::SubjectPublicKeyInfoOwned::from_der(spki_doc.as_bytes()).map_err(|e| {
            ProtocolError::Service {
                service: "wda_signer".to_owned(),
                message: format!("failed parsing SPKI DER: {e}"),
            }
        })?;

    let info = CertReqInfo {
        version: CsrVersion::V1,
        subject,
        public_key,
        attributes: Default::default(),
    };
    let info_der = info.to_der().map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding CertificationRequestInfo DER: {e}"),
    })?;

    let signing_key = SigningKey::<Sha256>::new(key.clone());
    let sig_bytes = signing_key.sign(&info_der).to_bytes();

    let algorithm = AlgorithmIdentifierOwned {
        oid: SHA_256_WITH_RSA_ENCRYPTION,
        parameters: Some(der::Any::null()),
    };
    let signature = BitString::from_bytes(&sig_bytes).map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding CSR signature bit string: {e}"),
    })?;

    let csr = CertReq {
        info,
        algorithm,
        signature,
    };
    csr.to_der().map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding PKCS#10 CSR DER: {e}"),
    })
}

/// Encode a DER PKCS#10 CSR to PEM (`-----BEGIN CERTIFICATE REQUEST-----`).
pub fn csr_der_to_pem(csr_der: &[u8]) -> ProtocolResult<String> {
    pem_rfc7468::encode_string("CERTIFICATE REQUEST", pem_rfc7468::LineEnding::LF, csr_der).map_err(
        |e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding CSR PEM: {e}"),
        },
    )
}

/// Generate a self-signed X.509 v3 RSA-2048 development certificate DER (useful for local
/// verification, testing, and custom code-signing identities).
pub fn generate_self_signed_dev_cert_der(
    key: &RsaPrivateKey,
    common_name: &str,
    team_id: &str,
) -> ProtocolResult<Vec<u8>> {
    let cn = common_name.trim();
    let ou = team_id.trim();
    if cn.is_empty() || ou.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "certificate common_name and team_id must not be empty".to_owned(),
        ));
    }

    let dn_str = format!("CN={cn},OU={ou},O=Apple Development");
    let name: Name = dn_str.parse().map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid certificate DN '{dn_str}': {e}"))
    })?;
    let pub_key = RsaPublicKey::from(key);
    let spki_doc = pub_key
        .to_public_key_der()
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding RSA SPKI: {e}"),
        })?;
    let subject_public_key_info = spki::SubjectPublicKeyInfoOwned::from_der(spki_doc.as_bytes())
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed decoding RSA SPKI: {e}"),
        })?;

    let mut serial_bytes = random_bytes::<16>()?;
    serial_bytes[0] &= 0x7f;
    serial_bytes[0] |= 0x01;
    let serial_number = SerialNumber::new(&serial_bytes).map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed creating X.509 serial number: {e}"),
    })?;

    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    let not_before = Time::try_from(UNIX_EPOCH + Duration::from_secs(now_secs.saturating_sub(300)))
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding cert not_before: {e}"),
        })?;
    let not_after =
        Time::try_from(UNIX_EPOCH + Duration::from_secs(now_secs.saturating_add(365 * 24 * 3600)))
            .map_err(|e| ProtocolError::Service {
                service: "wda_signer".to_owned(),
                message: format!("failed encoding cert not_after: {e}"),
            })?;

    let sig_alg = AlgorithmIdentifierOwned {
        oid: SHA_256_WITH_RSA_ENCRYPTION,
        parameters: Some(der::Any::null()),
    };

    let tbs_certificate = x509_cert::certificate::TbsCertificate {
        version: x509_cert::certificate::Version::V3,
        serial_number,
        signature: sig_alg.clone(),
        issuer: name.clone(),
        validity: Validity {
            not_before,
            not_after,
        },
        subject: name,
        subject_public_key_info,
        issuer_unique_id: None,
        subject_unique_id: None,
        extensions: None,
    };

    let tbs_der = tbs_certificate
        .to_der()
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding TBSCertificate DER: {e}"),
        })?;

    let signing_key = SigningKey::<Sha256>::new(key.clone());
    let sig_bytes = signing_key.sign(&tbs_der).to_bytes();
    let signature = BitString::from_bytes(&sig_bytes).map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding cert signature: {e}"),
    })?;

    let cert = Certificate {
        tbs_certificate,
        signature_algorithm: sig_alg,
        signature,
    };
    cert.to_der().map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding Certificate DER: {e}"),
    })
}

/// Extract and parse the embedded XML `<plist>...</plist>` dictionary from a `.mobileprovision`
/// CMS `SignedData` blob (or raw XML plist).
pub fn parse_mobileprovision_plist(cms_bytes: &[u8]) -> ProtocolResult<ProvisioningProfileInfo> {
    let start_marker = b"<plist";
    let end_marker = b"</plist>";

    let start = cms_bytes
        .windows(start_marker.len())
        .position(|w| w == start_marker)
        .ok_or_else(|| {
            ProtocolError::InvalidArgument(
                "mobileprovision payload missing embedded <plist> XML".to_owned(),
            )
        })?;
    let rel_end = cms_bytes[start..]
        .windows(end_marker.len())
        .position(|w| w == end_marker)
        .ok_or_else(|| {
            ProtocolError::InvalidArgument(
                "mobileprovision payload missing closing </plist> tag".to_owned(),
            )
        })?;
    let xml_slice = &cms_bytes[start..start + rel_end + end_marker.len()];

    let val: plist::Value = plist::from_bytes(xml_slice)?;
    let dict = val.into_dictionary().ok_or_else(|| {
        ProtocolError::InvalidArgument("mobileprovision plist root must be a dictionary".to_owned())
    })?;

    let uuid = dict
        .get("UUID")
        .and_then(plist::Value::as_string)
        .ok_or_else(|| {
            ProtocolError::InvalidArgument("mobileprovision plist missing 'UUID'".to_owned())
        })?
        .to_owned();
    let name = dict
        .get("Name")
        .and_then(plist::Value::as_string)
        .unwrap_or_default()
        .to_owned();

    let extract_str_array = |key: &str| -> Vec<String> {
        dict.get(key)
            .and_then(plist::Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(plist::Value::as_string)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    };

    let team_identifier = extract_str_array("TeamIdentifier");
    let application_identifier_prefix = extract_str_array("ApplicationIdentifierPrefix");
    let provisioned_devices = extract_str_array("ProvisionedDevices");

    let expiration_date = dict.get("ExpirationDate").and_then(|v| match v {
        plist::Value::Date(d) => Some(d.to_xml_format()),
        plist::Value::String(s) => Some(s.clone()),
        _ => None,
    });

    let developer_certificates = dict
        .get("DeveloperCertificates")
        .and_then(plist::Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(plist::Value::as_data)
                .map(|b| b.to_vec())
                .collect()
        })
        .unwrap_or_default();

    let entitlements = dict
        .get("Entitlements")
        .and_then(plist::Value::as_dictionary)
        .cloned()
        .unwrap_or_default();

    Ok(ProvisioningProfileInfo {
        uuid,
        name,
        team_identifier,
        application_identifier_prefix,
        expiration_date,
        provisioned_devices,
        developer_certificates,
        entitlements,
    })
}

// ============================================================================
// 4. ASN.1 DER Entitlements Encoder & RFC 5652 CMS SignedData Builder/Verifier
// ============================================================================

fn der_encode_tlv(tag: u8, value: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(1 + 5 + value.len());
    out.push(tag);
    let len = value.len();
    if len < 0x80 {
        out.push(len as u8);
    } else if len <= 0xff {
        out.push(0x81);
        out.push(len as u8);
    } else if len <= 0xffff {
        out.push(0x82);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else if len <= 0x00ff_ffff {
        out.push(0x83);
        let b = (len as u32).to_be_bytes();
        out.extend_from_slice(&b[1..]);
    } else {
        out.push(0x84);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(value);
    out
}

fn der_read_tlv(data: &[u8], offset: usize) -> ProtocolResult<(u8, usize, usize, usize)> {
    let &tag = data
        .get(offset)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated ASN.1 DER tag".to_owned()))?;
    let &first_len = data
        .get(offset + 1)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated ASN.1 DER length".to_owned()))?;
    let (val_start, len) = if first_len < 0x80 {
        (offset + 2, first_len as usize)
    } else {
        let num_bytes = (first_len & 0x7f) as usize;
        if num_bytes == 0 || num_bytes > 4 {
            return Err(ProtocolError::InvalidArgument(
                "unsupported ASN.1 DER indefinite or oversized length".to_owned(),
            ));
        }
        let len_slice = data
            .get(offset + 2..offset + 2 + num_bytes)
            .ok_or_else(|| {
                ProtocolError::InvalidArgument("truncated ASN.1 DER multi-byte length".to_owned())
            })?;
        let mut l = 0usize;
        for &b in len_slice {
            l = (l << 8) | (b as usize);
        }
        (offset + 2 + num_bytes, l)
    };
    let val_end = val_start
        .checked_add(len)
        .ok_or_else(|| ProtocolError::InvalidArgument("ASN.1 DER length overflow".to_owned()))?;
    if val_end > data.len() {
        return Err(ProtocolError::InvalidArgument(
            "ASN.1 DER value extends past end of buffer".to_owned(),
        ));
    }
    Ok((tag, val_start, val_end, val_end))
}

fn der_encode_signed_int(v: i64) -> Vec<u8> {
    let be = v.to_be_bytes();
    let mut start = 0usize;
    while start < 7 {
        let cur = be[start];
        let next = be[start + 1];
        if (cur == 0x00 && (next & 0x80) == 0) || (cur == 0xff && (next & 0x80) != 0) {
            start += 1;
        } else {
            break;
        }
    }
    der_encode_tlv(0x02, &be[start..])
}

fn encode_plist_value_der(val: &plist::Value) -> ProtocolResult<Vec<u8>> {
    match val {
        plist::Value::Boolean(b) => Ok(der_encode_tlv(0x01, &[if *b { 0xff } else { 0x00 }])),
        plist::Value::Integer(int) => {
            if let Some(s) = int.as_signed() {
                Ok(der_encode_signed_int(s))
            } else if let Some(u) = int.as_unsigned() {
                let be = u.to_be_bytes();
                let first_nz = be.iter().position(|&b| b != 0).unwrap_or(7);
                let mut bytes = Vec::with_capacity(9);
                if (be[first_nz] & 0x80) != 0 {
                    bytes.push(0x00);
                }
                bytes.extend_from_slice(&be[first_nz..]);
                Ok(der_encode_tlv(0x02, &bytes))
            } else {
                Ok(der_encode_signed_int(0))
            }
        }
        plist::Value::String(s) => Ok(der_encode_tlv(0x0c, s.as_bytes())),
        plist::Value::Data(d) => Ok(der_encode_tlv(0x04, d)),
        plist::Value::Array(arr) => {
            let mut inner = Vec::new();
            for elem in arr {
                inner.extend_from_slice(&encode_plist_value_der(elem)?);
            }
            Ok(der_encode_tlv(0x30, &inner))
        }
        plist::Value::Dictionary(dict) => encode_dict_pairs_der(dict),
        other => Err(ProtocolError::Unsupported(format!(
            "unsupported plist value type in DER entitlements: {other:?}"
        ))),
    }
}

fn encode_dict_pairs_der(dict: &plist::Dictionary) -> ProtocolResult<Vec<u8>> {
    let mut keys: Vec<&String> = dict.keys().collect();
    keys.sort();
    let mut seq_body = Vec::new();
    for k in keys {
        let mut pair = Vec::new();
        pair.extend_from_slice(&der_encode_tlv(0x0c, k.as_bytes()));
        pair.extend_from_slice(&encode_plist_value_der(&dict[k])?);
        seq_body.extend_from_slice(&der_encode_tlv(0x30, &pair));
    }
    Ok(der_encode_tlv(0x30, &seq_body))
}

/// Encode an Apple `Entitlements` plist dictionary into Apple AMFI ASN.1 DER entitlements format
/// (`APPLICATION 16` wrapping version `INTEGER 1` and canonical DER key/value pairs).
pub fn encode_entitlements_der(entitlements: &plist::Dictionary) -> ProtocolResult<Vec<u8>> {
    let mut body = Vec::new();
    body.extend_from_slice(&der_encode_signed_int(1));
    let mut keys: Vec<&String> = entitlements.keys().collect();
    keys.sort();
    let mut entries = Vec::new();
    for k in keys {
        let mut pair = Vec::new();
        pair.extend_from_slice(&der_encode_tlv(0x0c, k.as_bytes()));
        pair.extend_from_slice(&encode_plist_value_der(&entitlements[k])?);
        entries.extend_from_slice(&der_encode_tlv(0x30, &pair));
    }
    // SET OF (key, value) pairs inside `[CONTEXT 16]` (`0xb0`) / `SET` (`0x31`)
    let set_der = der_encode_tlv(0x31, &entries);
    body.extend_from_slice(&set_der);
    Ok(der_encode_tlv(0x70, &body))
}

const ID_DATA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.7.1");
const ID_SIGNED_DATA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.7.2");
const OID_CONTENT_TYPE: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.3");
const OID_MESSAGE_DIGEST: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.9.4");
const OID_SHA256: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.1");
const OID_RSA_ENCRYPTION: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.1");
const OID_APPLE_CDHASHES: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113635.100.9.1");
const OID_APPLE_CDHASHES2: ObjectIdentifier =
    ObjectIdentifier::new_unwrap("1.2.840.113635.100.9.2");

fn encode_alg_id_der(oid: ObjectIdentifier) -> ProtocolResult<Vec<u8>> {
    let alg = AlgorithmIdentifierOwned {
        oid,
        parameters: Some(der::Any::null()),
    };
    alg.to_der().map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding AlgorithmIdentifier DER: {e}"),
    })
}

fn encode_cms_attribute(oid: ObjectIdentifier, value_der: &[u8]) -> ProtocolResult<Vec<u8>> {
    let oid_der = oid.to_der().map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding attribute OID: {e}"),
    })?;
    let val_set = der_encode_tlv(0x31, value_der);
    let mut seq = Vec::with_capacity(oid_der.len() + val_set.len());
    seq.extend_from_slice(&oid_der);
    seq.extend_from_slice(&val_set);
    Ok(der_encode_tlv(0x30, &seq))
}

fn build_apple_cdhashes_xml(cd_sha256: &[u8; 32]) -> ProtocolResult<Vec<u8>> {
    let mut dict = plist::Dictionary::new();
    dict.insert(
        "cdhashes".into(),
        plist::Value::Array(vec![plist::Value::Data(cd_sha256[..20].to_vec())]),
    );
    let mut xml = Vec::new();
    plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(dict))?;
    Ok(xml)
}

const OID_SHA1_DIGEST: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.3.14.3.2.26");
const OID_SHA384_DIGEST: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.2");
const OID_SHA512_DIGEST: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.16.840.1.101.3.4.2.3");
const OID_SHA1_WITH_RSA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.5");
const OID_SHA256_WITH_RSA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.11");
const OID_SHA384_WITH_RSA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.12");
const OID_SHA512_WITH_RSA: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.113549.1.1.13");
const OID_EC_PUBLIC_KEY: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.10045.2.1");
const OID_ECDSA_WITH_SHA256: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.2");
const OID_ECDSA_WITH_SHA384: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.10045.4.3.3");
const OID_SECP256R1: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.2.840.10045.3.1.7");
const OID_SECP384R1: ObjectIdentifier = ObjectIdentifier::new_unwrap("1.3.132.0.34");

fn verify_signature_with_spki(
    spki: &spki::SubjectPublicKeyInfoOwned,
    sig_alg_oid: ObjectIdentifier,
    digest_alg_oid: Option<ObjectIdentifier>,
    message: &[u8],
    signature: &[u8],
) -> bool {
    let key_bytes = spki.subject_public_key.raw_bytes();
    if spki.algorithm.oid == OID_RSA_ENCRYPTION {
        let effective_alg = if sig_alg_oid == OID_RSA_ENCRYPTION {
            match digest_alg_oid {
                Some(d) if d == OID_SHA1_DIGEST => {
                    &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA1_FOR_LEGACY_USE_ONLY
                }
                Some(d) if d == OID_SHA256 => &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA256,
                Some(d) if d == OID_SHA384_DIGEST => {
                    &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA384
                }
                Some(d) if d == OID_SHA512_DIGEST => {
                    &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA512
                }
                _ => return false,
            }
        } else if sig_alg_oid == OID_SHA1_WITH_RSA {
            &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA1_FOR_LEGACY_USE_ONLY
        } else if sig_alg_oid == OID_SHA256_WITH_RSA {
            &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA256
        } else if sig_alg_oid == OID_SHA384_WITH_RSA {
            &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA384
        } else if sig_alg_oid == OID_SHA512_WITH_RSA {
            &aws_lc_rs::signature::RSA_PKCS1_2048_8192_SHA512
        } else {
            return false;
        };
        aws_lc_rs::signature::UnparsedPublicKey::new(effective_alg, key_bytes)
            .verify(message, signature)
            .is_ok()
    } else if spki.algorithm.oid == OID_EC_PUBLIC_KEY {
        let curve_oid = spki
            .algorithm
            .parameters
            .as_ref()
            .and_then(|p| p.to_der().ok())
            .and_then(|der_bytes| ObjectIdentifier::from_der(&der_bytes).ok());
        let effective_alg: &dyn aws_lc_rs::signature::VerificationAlgorithm = if curve_oid
            == Some(OID_SECP256R1)
            && (sig_alg_oid == OID_ECDSA_WITH_SHA256
                || (sig_alg_oid == OID_EC_PUBLIC_KEY && digest_alg_oid == Some(OID_SHA256)))
        {
            &aws_lc_rs::signature::ECDSA_P256_SHA256_ASN1
        } else if curve_oid == Some(OID_SECP384R1)
            && (sig_alg_oid == OID_ECDSA_WITH_SHA384
                || (sig_alg_oid == OID_EC_PUBLIC_KEY && digest_alg_oid == Some(OID_SHA384_DIGEST)))
        {
            &aws_lc_rs::signature::ECDSA_P384_SHA384_ASN1
        } else {
            return false;
        };
        aws_lc_rs::signature::UnparsedPublicKey::new(effective_alg, key_bytes)
            .verify(message, signature)
            .is_ok()
    } else {
        false
    }
}

/// Cryptographically verify that X.509 certificate `child_der` was signed by `issuer_der`
/// (verifying non-self-issued DN match + exact RSA PKCS#1 v1.5 or ECDSA signature over
/// `child.tbs_certificate` DER bytes using `issuer`'s SPKI public key).
pub fn verify_x509_cert_signed_by(child_der: &[u8], issuer_der: &[u8]) -> bool {
    if child_der == issuer_der {
        return false;
    }
    let (Ok(child), Ok(issuer)) = (
        Certificate::from_der(child_der),
        Certificate::from_der(issuer_der),
    ) else {
        return false;
    };
    let (Ok(child_issuer_der), Ok(child_subject_der), Ok(issuer_subject_der)) = (
        child.tbs_certificate.issuer.to_der(),
        child.tbs_certificate.subject.to_der(),
        issuer.tbs_certificate.subject.to_der(),
    ) else {
        return false;
    };
    // Reject self-issued leaf certificates and issuer DN mismatches.
    if child_issuer_der == child_subject_der || child_issuer_der != issuer_subject_der {
        return false;
    }
    if child.tbs_certificate.signature.oid != child.signature_algorithm.oid {
        return false;
    }
    let Ok(tbs_der) = child.tbs_certificate.to_der() else {
        return false;
    };
    verify_signature_with_spki(
        &issuer.tbs_certificate.subject_public_key_info,
        child.signature_algorithm.oid,
        None,
        &tbs_der,
        child.signature.raw_bytes(),
    )
}

fn cert_is_valid_at(cert: &Certificate, now: chrono::DateTime<Utc>) -> bool {
    let nb =
        chrono::DateTime::<Utc>::from(cert.tbs_certificate.validity.not_before.to_system_time());
    let na =
        chrono::DateTime::<Utc>::from(cert.tbs_certificate.validity.not_after.to_system_time());
    nb <= now && now <= na
}

fn verify_cert_chain_to_trusted_roots(
    leaf_der: &[u8],
    intermediates: &[&[u8]],
    trusted_roots: &[&[u8]],
    now: chrono::DateTime<Utc>,
) -> bool {
    let Ok(leaf_cert) = Certificate::from_der(leaf_der) else {
        return false;
    };
    if !cert_is_valid_at(&leaf_cert, now) {
        return false;
    }

    let mut current = leaf_der;
    let mut visited: Vec<&[u8]> = vec![leaf_der];
    for _depth in 0..6 {
        for &root in trusted_roots {
            if verify_x509_cert_signed_by(current, root) {
                if let Ok(root_cert) = Certificate::from_der(root) {
                    if cert_is_valid_at(&root_cert, now) {
                        return true;
                    }
                }
            }
        }
        let next_inter = intermediates.iter().copied().find(|&inter| {
            !visited.contains(&inter)
                && verify_x509_cert_signed_by(current, inter)
                && Certificate::from_der(inter)
                    .map(|c| cert_is_valid_at(&c, now))
                    .unwrap_or(false)
        });
        match next_inter {
            Some(inter) => {
                visited.push(inter);
                current = inter;
            }
            None => return false,
        }
    }
    false
}

/// Decode one or more X.509 certificates from PEM (concatenated `CERTIFICATE` blocks) or raw DER.
pub fn decode_x509_certs_pem_or_der(raw: &[u8]) -> ProtocolResult<Vec<Vec<u8>>> {
    if let Ok(text) = std::str::from_utf8(raw) {
        const BEGIN: &str = "-----BEGIN CERTIFICATE-----";
        const END: &str = "-----END CERTIFICATE-----";
        if text.contains(BEGIN) {
            let mut certs = Vec::new();
            let mut cursor = 0usize;
            while let Some(rel_start) = text[cursor..].find(BEGIN) {
                let body_start = cursor + rel_start + BEGIN.len();
                let Some(rel_end) = text[body_start..].find(END) else {
                    return Err(ProtocolError::InvalidArgument(
                        "unterminated PEM CERTIFICATE block".to_owned(),
                    ));
                };
                let b64: String = text[body_start..body_start + rel_end]
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                let der = BASE64_STD.decode(&b64).map_err(|e| {
                    ProtocolError::InvalidArgument(format!("invalid CERTIFICATE PEM base64: {e}"))
                })?;
                Certificate::from_der(&der).map_err(|e| {
                    ProtocolError::InvalidArgument(format!("invalid X.509 certificate in PEM: {e}"))
                })?;
                certs.push(der);
                cursor = body_start + rel_end + END.len();
            }
            if !certs.is_empty() {
                return Ok(certs);
            }
        }
    }
    Certificate::from_der(raw).map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid X.509 certificate DER: {e}"))
    })?;
    Ok(vec![raw.to_vec()])
}

fn cert_is_self_issued(cert: &Certificate) -> bool {
    let Ok(issuer_der) = cert.tbs_certificate.issuer.to_der() else {
        return true;
    };
    let Ok(subject_der) = cert.tbs_certificate.subject.to_der() else {
        return true;
    };
    issuer_der == subject_der
}

fn ber_read_tlv(
    data: &[u8],
    offset: usize,
    depth: usize,
) -> ProtocolResult<(u8, usize, usize, usize)> {
    if depth > 32 {
        return Err(ProtocolError::InvalidArgument(
            "ASN.1 BER nesting depth exceeded".to_owned(),
        ));
    }
    let &tag = data
        .get(offset)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated ASN.1 BER tag".to_owned()))?;
    let &first_len = data
        .get(offset + 1)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated ASN.1 BER length".to_owned()))?;
    if first_len == 0x80 {
        if (tag & 0x20) == 0 {
            return Err(ProtocolError::InvalidArgument(
                "ASN.1 BER indefinite length used on primitive tag".to_owned(),
            ));
        }
        let val_start = offset + 2;
        let mut cursor = val_start;
        loop {
            let b0 = *data.get(cursor).ok_or_else(|| {
                ProtocolError::InvalidArgument(
                    "unterminated ASN.1 BER indefinite-length TLV".to_owned(),
                )
            })?;
            let b1 = *data.get(cursor + 1).ok_or_else(|| {
                ProtocolError::InvalidArgument(
                    "unterminated ASN.1 BER indefinite-length TLV".to_owned(),
                )
            })?;
            if b0 == 0x00 && b1 == 0x00 {
                return Ok((tag, val_start, cursor, cursor + 2));
            }
            let (_, _, _, next) = ber_read_tlv(data, cursor, depth + 1)?;
            cursor = next;
        }
    }
    der_read_tlv(data, offset)
}

fn ber_collect_octet_string(
    data: &[u8],
    offset: usize,
    depth: usize,
    out: &mut Vec<u8>,
) -> ProtocolResult<usize> {
    let (tag, vs, ve, next) = ber_read_tlv(data, offset, depth)?;
    match tag {
        0x04 => {
            out.extend_from_slice(&data[vs..ve]);
            Ok(next)
        }
        0x24 => {
            let mut pos = vs;
            while pos < ve {
                pos = ber_collect_octet_string(data, pos, depth + 1, out)?;
            }
            Ok(next)
        }
        _ => Err(ProtocolError::InvalidArgument(format!(
            "expected ASN.1 OCTET STRING (0x04/0x24), got 0x{tag:02x}"
        ))),
    }
}

fn compute_cms_digest(digest_oid: ObjectIdentifier, data: &[u8]) -> ProtocolResult<Vec<u8>> {
    if digest_oid == OID_SHA1_DIGEST {
        Ok(sha1_bytes(data).to_vec())
    } else if digest_oid == OID_SHA256 {
        Ok(sha256_bytes(data).to_vec())
    } else if digest_oid == OID_SHA384_DIGEST {
        Ok(Sha384::digest(data).to_vec())
    } else if digest_oid == OID_SHA512_DIGEST {
        Ok(Sha512::digest(data).to_vec())
    } else {
        Err(ProtocolError::InvalidArgument(format!(
            "unsupported CMS digest algorithm OID: {digest_oid}"
        )))
    }
}

fn parse_provision_profile_from_verified_plist(
    xml_bytes: &[u8],
) -> ProtocolResult<(ProvisioningProfileInfo, bool)> {
    let val: plist::Value = plist::from_bytes(xml_bytes)?;
    let dict = val.into_dictionary().ok_or_else(|| {
        ProtocolError::InvalidArgument("mobileprovision plist root must be a dictionary".to_owned())
    })?;
    let provisions_all_devices = dict
        .get("ProvisionsAllDevices")
        .and_then(plist::Value::as_boolean)
        .unwrap_or(false);
    let info = parse_mobileprovision_plist(xml_bytes)?;
    Ok((info, provisions_all_devices))
}

fn verify_mobileprovision_cms_with_roots(
    profile_der: &[u8],
    trusted_roots: &[&[u8]],
    now: chrono::DateTime<Utc>,
) -> ProtocolResult<(ProvisioningProfileInfo, bool)> {
    let (ci_tag, ci_s, ci_e, _) = ber_read_tlv(profile_der, 0, 0).map_err(|e| {
        ProtocolError::InvalidArgument(format!(
            "mobileprovision is not a valid CMS SignedData envelope: {e}"
        ))
    })?;
    if ci_tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS ContentInfo must be a SEQUENCE".to_owned(),
        ));
    }
    let (oid_tag, oid_s, oid_e, next) = ber_read_tlv(profile_der, ci_s, 1)?;
    if oid_tag != 0x06 {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS ContentInfo missing contentType OID".to_owned(),
        ));
    }
    let content_type = ObjectIdentifier::from_bytes(&profile_der[oid_s..oid_e]).map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid mobileprovision CMS contentType OID: {e}"))
    })?;
    if content_type != ID_SIGNED_DATA {
        return Err(ProtocolError::InvalidArgument(format!(
            "mobileprovision CMS OID is {content_type}, expected id-signedData"
        )));
    }
    let (ctx_tag, sd_wrap_s, sd_wrap_e, _) = ber_read_tlv(profile_der, next, 1)?;
    if ctx_tag != 0xa0 || sd_wrap_e > ci_e {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS ContentInfo missing [0] SignedData".to_owned(),
        ));
    }
    let (sd_tag, sd_s, sd_e, _) = ber_read_tlv(profile_der, sd_wrap_s, 2)?;
    if sd_tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS SignedData must be a SEQUENCE".to_owned(),
        ));
    }

    let mut pos = sd_s;
    let (_, _, _, p1) = ber_read_tlv(profile_der, pos, 3)?; // version
    pos = p1;
    let (_, _, _, p2) = ber_read_tlv(profile_der, pos, 3)?; // digestAlgorithms
    pos = p2;
    let (eci_tag, eci_s, eci_e, p3) = ber_read_tlv(profile_der, pos, 3)?; // encapContentInfo
    if eci_tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS encapContentInfo must be a SEQUENCE".to_owned(),
        ));
    }
    let (ec_oid_tag, ec_oid_s, ec_oid_e, ec_next) = ber_read_tlv(profile_der, eci_s, 4)?;
    if ec_oid_tag != 0x06
        || ObjectIdentifier::from_bytes(&profile_der[ec_oid_s..ec_oid_e]).ok() != Some(ID_DATA)
    {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS encapContentInfo must contain id-data".to_owned(),
        ));
    }
    if ec_next >= eci_e {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS encapContentInfo missing encapsulated plist eContent".to_owned(),
        ));
    }
    let (ec_ctx_tag, ec_vs, ec_ve, _) = ber_read_tlv(profile_der, ec_next, 4)?;
    if ec_ctx_tag != 0xa0 {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS encapContentInfo missing [0] eContent".to_owned(),
        ));
    }
    let mut econtent = Vec::new();
    let mut ec_pos = ec_vs;
    while ec_pos < ec_ve {
        ec_pos = ber_collect_octet_string(profile_der, ec_pos, 5, &mut econtent)?;
    }
    if econtent.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS eContent is empty".to_owned(),
        ));
    }
    pos = p3;

    let mut certs_der: Vec<&[u8]> = Vec::new();
    let mut signer_infos_range: Option<(usize, usize)> = None;
    while pos < sd_e {
        let (t, vs, ve, np) = ber_read_tlv(profile_der, pos, 3)?;
        if t == 0xa0 {
            let mut cpos = vs;
            while cpos < ve {
                let (ctag, _, _, cend) = ber_read_tlv(profile_der, cpos, 4)?;
                if ctag == 0x30 {
                    certs_der.push(&profile_der[cpos..cend]);
                }
                cpos = cend;
            }
        } else if t == 0x31 {
            signer_infos_range = Some((vs, ve));
        }
        pos = np;
    }

    if certs_der.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS SignedData missing embedded certificates".to_owned(),
        ));
    }
    let (si_set_s, si_set_e) = signer_infos_range.ok_or_else(|| {
        ProtocolError::InvalidArgument(
            "mobileprovision CMS SignedData missing signerInfos".to_owned(),
        )
    })?;
    if si_set_s >= si_set_e {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS SignedData has empty signerInfos".to_owned(),
        ));
    }

    let mut parsed_certs: Vec<(&[u8], Certificate)> = Vec::with_capacity(certs_der.len());
    for &cder in &certs_der {
        let parsed = Certificate::from_der(cder).map_err(|e| {
            ProtocolError::InvalidArgument(format!(
                "failed parsing mobileprovision CMS certificate: {e}"
            ))
        })?;
        parsed_certs.push((cder, parsed));
    }

    // Verify at least one SignerInfo cryptographically validates BOTH the encapsulated plist
    // digest/signature AND chains up to `trusted_roots`.
    let mut si_cursor = si_set_s;
    let mut verified_any_signer = false;
    while si_cursor < si_set_e {
        let (si_tag, si_s, si_e, si_next) = ber_read_tlv(profile_der, si_cursor, 4)?;
        si_cursor = si_next;
        if si_tag != 0x30 {
            continue;
        }
        let mut sp = si_s;
        let (_, _, _, n1) = ber_read_tlv(profile_der, sp, 5)?; // version
        sp = n1;
        let (sid_tag, sid_s, sid_e, n2) = ber_read_tlv(profile_der, sp, 5)?; // sid
        sp = n2;
        let (dig_alg_tag, dig_s, _, n3) = ber_read_tlv(profile_der, sp, 5)?; // digestAlgorithm
        if dig_alg_tag != 0x30 {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS SignerInfo digestAlgorithm must be a SEQUENCE".to_owned(),
            ));
        }
        let (dig_oid_tag, dig_oid_s, dig_oid_e, _) = ber_read_tlv(profile_der, dig_s, 6)?;
        if dig_oid_tag != 0x06 {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS SignerInfo missing digestAlgorithm OID".to_owned(),
            ));
        }
        let digest_oid =
            ObjectIdentifier::from_bytes(&profile_der[dig_oid_s..dig_oid_e]).map_err(|e| {
                ProtocolError::InvalidArgument(format!(
                    "invalid mobileprovision CMS digestAlgorithm OID: {e}"
                ))
            })?;
        sp = n3;

        // Optional [0] signedAttrs
        let (next_tag, next_s, next_e, n4) = ber_read_tlv(profile_der, sp, 5)?;
        let (signed_attrs_slice, sig_alg_pos) = if next_tag == 0xa0 {
            (Some(&profile_der[next_s..next_e]), n4)
        } else {
            (None, sp)
        };

        let (sig_alg_tag, sa_seq_s, _, n5) = ber_read_tlv(profile_der, sig_alg_pos, 5)?;
        if sig_alg_tag != 0x30 {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS SignerInfo signatureAlgorithm must be a SEQUENCE".to_owned(),
            ));
        }
        let (sa_oid_tag, sa_oid_s, sa_oid_e, _) = ber_read_tlv(profile_der, sa_seq_s, 6)?;
        if sa_oid_tag != 0x06 {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS SignerInfo missing signatureAlgorithm OID".to_owned(),
            ));
        }
        let sig_alg_oid =
            ObjectIdentifier::from_bytes(&profile_der[sa_oid_s..sa_oid_e]).map_err(|e| {
                ProtocolError::InvalidArgument(format!(
                    "invalid mobileprovision CMS signatureAlgorithm OID: {e}"
                ))
            })?;
        let (sig_tag, sig_s, sig_e, _) = ber_read_tlv(profile_der, n5, 5)?;
        if sig_tag != 0x04 || sig_e > si_e {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS SignerInfo missing signature OCTET STRING".to_owned(),
            ));
        }
        let raw_sig = &profile_der[sig_s..sig_e];

        // Match signer certificate via IssuerAndSerialNumber.
        let signer_entry = if sid_tag == 0x30 {
            let (_, _, _, iss_end) = ber_read_tlv(profile_der, sid_s, 6)?;
            let (_, _, _, ser_end) = ber_read_tlv(profile_der, iss_end, 6)?;
            if ser_end > sid_e {
                return Err(ProtocolError::InvalidArgument(
                    "malformed mobileprovision CMS IssuerAndSerialNumber".to_owned(),
                ));
            }
            let want_issuer = &profile_der[sid_s..iss_end];
            let want_serial = &profile_der[iss_end..ser_end];
            parsed_certs.iter().find(|(_, c)| {
                c.tbs_certificate.issuer.to_der().ok().as_deref() == Some(want_issuer)
                    && c.tbs_certificate.serial_number.to_der().ok().as_deref() == Some(want_serial)
            })
        } else {
            None
        };
        let Some(&(signer_der, ref signer_cert)) = signer_entry else {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS CertificateSet missing signer matching SignerInfo".to_owned(),
            ));
        };

        // Verify cryptographic signature + encapsulated content digest.
        let expected_digest = compute_cms_digest(digest_oid, &econtent)?;
        let sig_ok = if let Some(sa_inner) = signed_attrs_slice {
            let mut apos = 0usize;
            let mut found_md: Option<Vec<u8>> = None;
            while apos < sa_inner.len() {
                let (atag, as_s, as_e, anext) = ber_read_tlv(sa_inner, apos, 6)?;
                if atag == 0x30 {
                    let (aoid_t, aoid_s, aoid_e, aval_pos) = ber_read_tlv(sa_inner, as_s, 7)?;
                    if aoid_t == 0x06 && aval_pos < as_e {
                        if let Ok(aoid) = ObjectIdentifier::from_bytes(&sa_inner[aoid_s..aoid_e]) {
                            if aoid == OID_MESSAGE_DIGEST {
                                let (set_t, set_s, _, _) = ber_read_tlv(sa_inner, aval_pos, 7)?;
                                if set_t == 0x31 {
                                    let (oct_t, oct_s, oct_e, _) =
                                        ber_read_tlv(sa_inner, set_s, 8)?;
                                    if oct_t == 0x04 {
                                        found_md = Some(sa_inner[oct_s..oct_e].to_vec());
                                    }
                                }
                            }
                        }
                    }
                }
                apos = anext;
            }
            if found_md.as_deref() != Some(expected_digest.as_slice()) {
                return Err(ProtocolError::InvalidArgument(
                    "mobileprovision CMS messageDigest does not match encapsulated plist"
                        .to_owned(),
                ));
            }
            let signed_attrs_set_der = der_encode_tlv(0x31, sa_inner);
            verify_signature_with_spki(
                &signer_cert.tbs_certificate.subject_public_key_info,
                sig_alg_oid,
                Some(digest_oid),
                &signed_attrs_set_der,
                raw_sig,
            )
        } else {
            verify_signature_with_spki(
                &signer_cert.tbs_certificate.subject_public_key_info,
                sig_alg_oid,
                Some(digest_oid),
                &econtent,
                raw_sig,
            )
        };
        if !sig_ok {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS cryptographic signature verification failed".to_owned(),
            ));
        }

        // Verify signer certificate validity; when explicit trust roots are supplied
        // (e.g. via `--apple-ca`), verify full cryptographic chaining to those roots.
        // Without explicit roots, still reject expired or self-issued signer certificates.
        if !trusted_roots.is_empty() {
            if !verify_cert_chain_to_trusted_roots(signer_der, &certs_der, trusted_roots, now) {
                return Err(ProtocolError::InvalidArgument(
                    "mobileprovision CMS signer certificate does not chain to any supplied trusted CA certificate"
                        .to_owned(),
                ));
            }
        } else if !cert_is_valid_at(signer_cert, now) || cert_is_self_issued(signer_cert) {
            return Err(ProtocolError::InvalidArgument(
                "mobileprovision CMS signer certificate is expired or self-issued".to_owned(),
            ));
        }
        verified_any_signer = true;
        break;
    }

    if !verified_any_signer {
        return Err(ProtocolError::InvalidArgument(
            "mobileprovision CMS contained no verifiable SignerInfo".to_owned(),
        ));
    }

    parse_provision_profile_from_verified_plist(&econtent)
}

fn bundle_id_matches_app_id_pattern(pattern: &str, expected_bundle_id: &str) -> bool {
    let pattern = pattern.trim();
    let bid = expected_bundle_id.trim();
    if pattern.is_empty() || bid.is_empty() {
        return false;
    }
    if pattern == "*" {
        return true;
    }
    if let Some(prefix) = pattern.strip_suffix(".*") {
        return bid == prefix
            || bid
                .strip_prefix(prefix)
                .is_some_and(|rest| rest.starts_with('.'));
    }
    if let Some(prefix) = pattern.strip_suffix('*') {
        return bid.starts_with(prefix);
    }
    pattern == bid
}

fn verify_signing_materials_with_trust(
    cert_der: &[u8],
    profile_der: &[u8],
    expected_bundle_id: Option<&str>,
    expected_udid: Option<&str>,
    trusted_ca_certs_der: &[&[u8]],
    now: chrono::DateTime<Utc>,
) -> ProtocolResult<()> {
    // (a) Leaf cert must parse as valid X.509, be valid now, and not be self-issued.
    //     When explicit CA certificates are provided (e.g. via `--apple-ca`), verify
    //     cryptographic issuance/chaining against them.
    let leaf_cert = Certificate::from_der(cert_der).map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid leaf X.509 certificate DER: {e}"))
    })?;
    if !cert_is_valid_at(&leaf_cert, now) {
        return Err(ProtocolError::InvalidArgument(
            "leaf signing certificate is expired or not yet valid".to_owned(),
        ));
    }
    if cert_is_self_issued(&leaf_cert) {
        return Err(ProtocolError::InvalidArgument(
            "signing certificate is self-issued (not CA-issued)".to_owned(),
        ));
    }
    if !trusted_ca_certs_der.is_empty() {
        let leaf_trusted = trusted_ca_certs_der
            .iter()
            .copied()
            .any(|issuer| verify_x509_cert_signed_by(cert_der, issuer))
            || verify_cert_chain_to_trusted_roots(
                cert_der,
                trusted_ca_certs_der,
                trusted_ca_certs_der,
                now,
            );
        if !leaf_trusted {
            return Err(ProtocolError::InvalidArgument(
                "signing certificate is not cryptographically issued by any supplied trusted CA"
                    .to_owned(),
            ));
        }
    }

    // (b) Provisioning profile must have a cryptographically valid CMS signature (and chain
    //     to `trusted_ca_certs_der` when supplied).
    let (profile, provisions_all_devices) =
        verify_mobileprovision_cms_with_roots(profile_der, trusted_ca_certs_der, now)?;

    // (c) Profile must not be expired.
    let exp_str = profile.expiration_date.as_deref().ok_or_else(|| {
        ProtocolError::InvalidArgument("provisioning profile is missing ExpirationDate".to_owned())
    })?;
    let exp_dt = chrono::DateTime::parse_from_rfc3339(exp_str)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| {
            ProtocolError::InvalidArgument(format!(
                "invalid provisioning profile ExpirationDate '{exp_str}': {e}"
            ))
        })?;
    if exp_dt <= now {
        return Err(ProtocolError::InvalidArgument(format!(
            "provisioning profile expired at {exp_str}"
        )));
    }

    // (d) Profile `DeveloperCertificates` must contain the exact leaf `cert_der`.
    if !profile
        .developer_certificates
        .iter()
        .any(|c| c.as_slice() == cert_der)
    {
        return Err(ProtocolError::InvalidArgument(
            "provisioning profile DeveloperCertificates does not contain the provided signing certificate"
                .to_owned(),
        ));
    }

    // (e) If `expected_bundle_id` is provided, verify TeamIdentifier + application-identifier authorization.
    if let Some(bundle_id) = expected_bundle_id.map(str::trim).filter(|s| !s.is_empty()) {
        let app_id = profile
            .entitlements
            .get("application-identifier")
            .or_else(|| profile.entitlements.get("com.apple.application-identifier"))
            .and_then(plist::Value::as_string)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProtocolError::InvalidArgument(
                    "provisioning profile Entitlements missing application-identifier".to_owned(),
                )
            })?;
        let (team_prefix, id_pattern) = app_id.split_once('.').ok_or_else(|| {
            ProtocolError::InvalidArgument(format!(
                "malformed provisioning profile application-identifier '{app_id}'"
            ))
        })?;
        if !profile.team_identifier.is_empty()
            && !profile.team_identifier.iter().any(|t| t == team_prefix)
            && !profile
                .application_identifier_prefix
                .iter()
                .any(|p| p == team_prefix)
        {
            return Err(ProtocolError::InvalidArgument(format!(
                "provisioning profile application-identifier prefix '{team_prefix}' does not match TeamIdentifier {:?}",
                profile.team_identifier
            )));
        }
        if !bundle_id_matches_app_id_pattern(id_pattern, bundle_id) {
            return Err(ProtocolError::InvalidArgument(format!(
                "provisioning profile application-identifier '{app_id}' does not authorize bundle ID '{bundle_id}'"
            )));
        }
    }

    // (f) If `expected_udid` is provided and profile does not set `ProvisionsAllDevices: true`,
    // require `expected_udid` in `ProvisionedDevices`.
    if let Some(udid) = expected_udid.map(str::trim).filter(|s| !s.is_empty()) {
        if !provisions_all_devices
            && !profile
                .provisioned_devices
                .iter()
                .any(|d| d.eq_ignore_ascii_case(udid))
        {
            return Err(ProtocolError::InvalidArgument(format!(
                "provisioning profile ProvisionedDevices does not include target device UDID '{udid}'"
            )));
        }
    }

    Ok(())
}

/// Cryptographically verify BYO signing materials (`cert_der` + `.mobileprovision` CMS `profile_der`):
/// - Leaf `cert_der` must be valid now and non-self-issued; when `trusted_ca_certs_der` is non-empty
///   (e.g. user-supplied `--apple-ca` WWDR/Root certificates), `cert_der` must cryptographically chain
///   to those CA certificates.
/// - `profile_der` must be a cryptographically valid CMS `SignedData` envelope whose signer signature
///   and encapsulated plist digest verify (and chain to `trusted_ca_certs_der` when provided).
/// - Profile must not be expired and must contain exact `cert_der` in `DeveloperCertificates`.
/// - If `expected_bundle_id` is supplied, `Entitlements.application-identifier` (including wildcards)
///   and `TeamIdentifier` must authorize `expected_bundle_id`.
/// - If `expected_udid` is supplied, `ProvisionedDevices` must contain `expected_udid` (unless
///   `ProvisionsAllDevices: true`).
pub fn verify_signing_materials(
    cert_der: &[u8],
    profile_der: &[u8],
    expected_bundle_id: Option<&str>,
    expected_udid: Option<&str>,
    trusted_ca_certs_der: &[&[u8]],
) -> ProtocolResult<()> {
    verify_signing_materials_with_trust(
        cert_der,
        profile_der,
        expected_bundle_id,
        expected_udid,
        trusted_ca_certs_der,
        Utc::now(),
    )
}

/// Build an RFC 5652 DER CMS `SignedData` blob signing `code_directory_bytes` with RSA-2048
/// PKCS#1 v1.5 SHA-256, embedding `cert_der` and including Apple `CDHashes` / `CDHashes2`
/// signed attributes. To include intermediate CA certificates (e.g. a user-supplied WWDR CA),
/// call [`build_cms_signed_data_with_chain`].
pub fn build_cms_signed_data(
    key: &RsaPrivateKey,
    cert_der: &[u8],
    code_directory_bytes: &[u8],
) -> ProtocolResult<Vec<u8>> {
    build_cms_signed_data_with_chain(key, cert_der, &[], code_directory_bytes)
}

/// Build an RFC 5652 DER CMS `SignedData` blob signing `code_directory_bytes` with RSA-2048
/// PKCS#1 v1.5 SHA-256, embedding `cert_der` plus all `intermediate_certs_der` inside the
/// `SignedData.certificates` `CertificateSet` (`[0] IMPLICIT SET OF Certificate`), and including
/// Apple `CDHashes` / `CDHashes2` signed attributes.
pub fn build_cms_signed_data_with_chain(
    key: &RsaPrivateKey,
    cert_der: &[u8],
    intermediate_certs_der: &[&[u8]],
    code_directory_bytes: &[u8],
) -> ProtocolResult<Vec<u8>> {
    let cert = Certificate::from_der(cert_der).map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid X.509 development certificate DER: {e}"))
    })?;
    let mut cert_set_entries: Vec<&[u8]> = vec![cert_der];
    for &inter_der in intermediate_certs_der {
        if inter_der.is_empty() || cert_set_entries.contains(&inter_der) {
            continue;
        }
        Certificate::from_der(inter_der).map_err(|e| {
            ProtocolError::InvalidArgument(format!(
                "invalid X.509 intermediate certificate DER: {e}"
            ))
        })?;
        cert_set_entries.push(inter_der);
    }
    // Canonical DER SET OF ordering (X.690 §11.6): sort lexicographically by encoded DER bytes.
    cert_set_entries.sort_unstable();
    let mut cert_set_concat = Vec::with_capacity(cert_set_entries.iter().map(|c| c.len()).sum());
    for c in &cert_set_entries {
        cert_set_concat.extend_from_slice(c);
    }

    let cd_hash = sha256_bytes(code_directory_bytes);
    let sha256_alg_der = encode_alg_id_der(OID_SHA256)?;
    let rsa_alg_der = encode_alg_id_der(OID_RSA_ENCRYPTION)?;

    // Build signedAttrs (DER-sorted SET OF Attribute).
    let id_data_der = ID_DATA.to_der().map_err(|e| ProtocolError::Service {
        service: "wda_signer".to_owned(),
        message: format!("failed encoding id-data OID: {e}"),
    })?;
    let attr_content_type = encode_cms_attribute(OID_CONTENT_TYPE, &id_data_der)?;
    let digest_octets = OctetString::new(cd_hash.to_vec())
        .and_then(|o| o.to_der())
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding messageDigest: {e}"),
        })?;
    let attr_message_digest = encode_cms_attribute(OID_MESSAGE_DIGEST, &digest_octets)?;

    let cdhashes_xml = build_apple_cdhashes_xml(&cd_hash)?;
    let cdhashes_xml_octets = der_encode_tlv(0x04, &cdhashes_xml);
    let attr_cdhashes = encode_cms_attribute(OID_APPLE_CDHASHES, &cdhashes_xml_octets)?;

    let mut cdhashes2_seq = Vec::new();
    cdhashes2_seq.extend_from_slice(&sha256_alg_der);
    cdhashes2_seq.extend_from_slice(&der_encode_tlv(0x04, &cd_hash));
    let attr_cdhashes2 =
        encode_cms_attribute(OID_APPLE_CDHASHES2, &der_encode_tlv(0x30, &cdhashes2_seq))?;

    let mut attrs = vec![
        attr_content_type,
        attr_message_digest,
        attr_cdhashes,
        attr_cdhashes2,
    ];
    // Canonical DER SET OF ordering: lexicographic sort of encoded elements.
    attrs.sort();
    let mut attrs_concat = Vec::new();
    for a in &attrs {
        attrs_concat.extend_from_slice(a);
    }

    // RFC 5652 §5.4: sign EXPLICIT SET (`0x31`) encoding of signedAttrs.
    let signed_attrs_for_sig = der_encode_tlv(0x31, &attrs_concat);
    let signing_key = SigningKey::<Sha256>::new(key.clone());
    let sig_bytes = signing_key.sign(&signed_attrs_for_sig).to_bytes();

    // SignerIdentifier ::= IssuerAndSerialNumber
    let issuer_der = cert
        .tbs_certificate
        .issuer
        .to_der()
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding cert issuer: {e}"),
        })?;
    let serial_der =
        cert.tbs_certificate
            .serial_number
            .to_der()
            .map_err(|e| ProtocolError::Service {
                service: "wda_signer".to_owned(),
                message: format!("failed encoding cert serial: {e}"),
            })?;
    let mut ias = Vec::with_capacity(issuer_der.len() + serial_der.len());
    ias.extend_from_slice(&issuer_der);
    ias.extend_from_slice(&serial_der);
    let sid_der = der_encode_tlv(0x30, &ias);

    // SignerInfo
    let mut signer_info_body = Vec::new();
    signer_info_body.extend_from_slice(&der_encode_signed_int(1)); // version = 1
    signer_info_body.extend_from_slice(&sid_der);
    signer_info_body.extend_from_slice(&sha256_alg_der);
    signer_info_body.extend_from_slice(&der_encode_tlv(0xa0, &attrs_concat)); // [0] IMPLICIT signedAttrs
    signer_info_body.extend_from_slice(&rsa_alg_der);
    signer_info_body.extend_from_slice(&der_encode_tlv(0x04, &sig_bytes));
    let signer_info_der = der_encode_tlv(0x30, &signer_info_body);

    // SignedData
    let mut signed_data_body = Vec::new();
    signed_data_body.extend_from_slice(&der_encode_signed_int(1)); // version = 1
    signed_data_body.extend_from_slice(&der_encode_tlv(0x31, &sha256_alg_der)); // digestAlgorithms
    signed_data_body.extend_from_slice(&der_encode_tlv(0x30, &id_data_der)); // encapContentInfo (detached)
    signed_data_body.extend_from_slice(&der_encode_tlv(0xa0, &cert_set_concat)); // [0] IMPLICIT certificates
    signed_data_body.extend_from_slice(&der_encode_tlv(0x31, &signer_info_der)); // signerInfos
    let signed_data_der = der_encode_tlv(0x30, &signed_data_body);

    // ContentInfo
    let id_signed_data_der = ID_SIGNED_DATA
        .to_der()
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding id-signedData OID: {e}"),
        })?;
    let mut content_info_body = Vec::new();
    content_info_body.extend_from_slice(&id_signed_data_der);
    content_info_body.extend_from_slice(&der_encode_tlv(0xa0, &signed_data_der));
    Ok(der_encode_tlv(0x30, &content_info_body))
}

/// Extract all DER-encoded X.509 certificates embedded in an RFC 5652 CMS `SignedData` blob.
pub fn extract_cms_certificates(cms_der: &[u8]) -> ProtocolResult<Vec<Vec<u8>>> {
    let (tag, ci_start, ci_end, _) = der_read_tlv(cms_der, 0)?;
    if tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "CMS ContentInfo must be a DER SEQUENCE".to_owned(),
        ));
    }
    let (oid_tag, oid_s, oid_e, next) = der_read_tlv(cms_der, ci_start)?;
    if oid_tag != 0x06 {
        return Err(ProtocolError::InvalidArgument(
            "CMS ContentInfo missing contentType OID".to_owned(),
        ));
    }
    let content_type = ObjectIdentifier::from_bytes(&cms_der[oid_s..oid_e])
        .map_err(|e| ProtocolError::InvalidArgument(format!("invalid CMS contentType OID: {e}")))?;
    if content_type != ID_SIGNED_DATA {
        return Err(ProtocolError::InvalidArgument(format!(
            "CMS ContentInfo OID is {content_type}, expected id-signedData"
        )));
    }
    let (ctx_tag, sd_wrap_s, sd_wrap_e, _) = der_read_tlv(cms_der, next)?;
    if ctx_tag != 0xa0 || sd_wrap_e > ci_end {
        return Err(ProtocolError::InvalidArgument(
            "CMS ContentInfo missing [0] SignedData".to_owned(),
        ));
    }
    let (sd_tag, sd_s, sd_e, _) = der_read_tlv(cms_der, sd_wrap_s)?;
    if sd_tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "CMS SignedData must be a SEQUENCE".to_owned(),
        ));
    }
    let mut pos = sd_s;
    let (_, _, _, p1) = der_read_tlv(cms_der, pos)?;
    pos = p1;
    let (_, _, _, p2) = der_read_tlv(cms_der, pos)?;
    pos = p2;
    let (_, _, _, p3) = der_read_tlv(cms_der, pos)?;
    pos = p3;

    let mut certs = Vec::new();
    while pos < sd_e {
        let (t, vs, ve, np) = der_read_tlv(cms_der, pos)?;
        if t == 0xa0 {
            let mut cpos = vs;
            while cpos < ve {
                let (ctag, _, _, cend) = der_read_tlv(cms_der, cpos)?;
                if ctag == 0x30 {
                    certs.push(cms_der[cpos..cend].to_vec());
                }
                cpos = cend;
            }
        }
        pos = np;
    }
    Ok(certs)
}

/// Summary produced by [`verify_cms_signed_data`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CmsVerifySummary {
    pub signer_subject: String,
    pub message_digest_hex: String,
    pub has_apple_cdhashes_attr: bool,
    pub signature_valid: bool,
    #[serde(default)]
    pub certificate_count: usize,
    #[serde(default)]
    pub has_wwdr_g3_intermediate: bool,
}

/// Cryptographically verify an RFC 5652 CMS `SignedData` blob against `code_directory_bytes`.
pub fn verify_cms_signed_data(
    cms_der: &[u8],
    code_directory_bytes: &[u8],
) -> ProtocolResult<CmsVerifySummary> {
    // ContentInfo SEQUENCE
    let (tag, ci_start, ci_end, _) = der_read_tlv(cms_der, 0)?;
    if tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "CMS ContentInfo must be a DER SEQUENCE".to_owned(),
        ));
    }
    let (oid_tag, oid_s, oid_e, next) = der_read_tlv(cms_der, ci_start)?;
    if oid_tag != 0x06 {
        return Err(ProtocolError::InvalidArgument(
            "CMS ContentInfo missing contentType OID".to_owned(),
        ));
    }
    let content_type = ObjectIdentifier::from_bytes(&cms_der[oid_s..oid_e])
        .map_err(|e| ProtocolError::InvalidArgument(format!("invalid CMS contentType OID: {e}")))?;
    if content_type != ID_SIGNED_DATA {
        return Err(ProtocolError::InvalidArgument(format!(
            "CMS ContentInfo OID is {content_type}, expected id-signedData"
        )));
    }
    let (ctx_tag, sd_wrap_s, sd_wrap_e, _) = der_read_tlv(cms_der, next)?;
    if ctx_tag != 0xa0 || sd_wrap_e > ci_end {
        return Err(ProtocolError::InvalidArgument(
            "CMS ContentInfo missing [0] SignedData".to_owned(),
        ));
    }
    let (sd_tag, sd_s, sd_e, _) = der_read_tlv(cms_der, sd_wrap_s)?;
    if sd_tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "CMS SignedData must be a SEQUENCE".to_owned(),
        ));
    }

    // Walk SignedData fields: version, digestAlgorithms, encapContentInfo, [0] certs, signerInfos
    let mut pos = sd_s;
    let (_, _, _, p1) = der_read_tlv(cms_der, pos)?; // version
    pos = p1;
    let (_, _, _, p2) = der_read_tlv(cms_der, pos)?; // digestAlgorithms
    pos = p2;
    let (_, _, _, p3) = der_read_tlv(cms_der, pos)?; // encapContentInfo
    pos = p3;

    let mut certs_der: Vec<&[u8]> = Vec::new();
    let mut signer_infos_range: Option<(usize, usize)> = None;
    while pos < sd_e {
        let (t, vs, ve, np) = der_read_tlv(cms_der, pos)?;
        if t == 0xa0 {
            let mut cpos = vs;
            while cpos < ve {
                let (ctag, _, _, cend) = der_read_tlv(cms_der, cpos)?;
                if ctag == 0x30 {
                    certs_der.push(&cms_der[cpos..cend]);
                }
                cpos = cend;
            }
        } else if t == 0x31 {
            signer_infos_range = Some((vs, ve));
        }
        pos = np;
    }

    if certs_der.is_empty() {
        return Err(ProtocolError::InvalidArgument(
            "CMS SignedData missing embedded X.509 certificate".to_owned(),
        ));
    }
    let (si_set_s, _) = signer_infos_range.ok_or_else(|| {
        ProtocolError::InvalidArgument("CMS SignedData missing signerInfos".to_owned())
    })?;

    // Parse first SignerInfo
    let (si_tag, si_s, si_e, _) = der_read_tlv(cms_der, si_set_s)?;
    if si_tag != 0x30 {
        return Err(ProtocolError::InvalidArgument(
            "CMS SignerInfo must be a SEQUENCE".to_owned(),
        ));
    }
    let mut sp = si_s;
    let (_, _, _, n1) = der_read_tlv(cms_der, sp)?; // version
    sp = n1;
    let (sid_tag, sid_s, sid_e, n2) = der_read_tlv(cms_der, sp)?; // sid (IssuerAndSerialNumber)
    sp = n2;
    let (_, _, _, n3) = der_read_tlv(cms_der, sp)?; // digestAlgorithm
    sp = n3;

    let (sa_tag, sa_s, sa_e, n4) = der_read_tlv(cms_der, sp)?;
    if sa_tag != 0xa0 {
        return Err(ProtocolError::InvalidArgument(
            "CMS SignerInfo missing [0] signedAttrs".to_owned(),
        ));
    }
    sp = n4;
    let (_, _, _, n5) = der_read_tlv(cms_der, sp)?; // signatureAlgorithm
    sp = n5;
    let (sig_tag, sig_s, sig_e, _) = der_read_tlv(cms_der, sp)?;
    if sig_tag != 0x04 || sig_e > si_e {
        return Err(ProtocolError::InvalidArgument(
            "CMS SignerInfo missing signature OCTET STRING".to_owned(),
        ));
    }
    let raw_sig = &cms_der[sig_s..sig_e];

    // Parse every embedded certificate and match SignerInfo.sid (`IssuerAndSerialNumber`) so
    // multi-cert chains (e.g. leaf + Apple WWDR G3 intermediate) work in any canonical DER order.
    let mut parsed_certs: Vec<(&[u8], Certificate)> = Vec::with_capacity(certs_der.len());
    for &cder in &certs_der {
        let parsed = Certificate::from_der(cder).map_err(|e| {
            ProtocolError::InvalidArgument(format!("failed parsing CMS embedded certificate: {e}"))
        })?;
        parsed_certs.push((cder, parsed));
    }
    let certificate_count = parsed_certs.len();

    let sid_issuer_serial: Option<(&[u8], &[u8])> = if sid_tag == 0x30 {
        let (_, _, _, iss_end) = der_read_tlv(cms_der, sid_s)?;
        let (_, _, _, ser_end) = der_read_tlv(cms_der, iss_end)?;
        if ser_end <= sid_e {
            Some((&cms_der[sid_s..iss_end], &cms_der[iss_end..ser_end]))
        } else {
            None
        }
    } else {
        None
    };

    let (signer_der, cert) = if let Some((want_issuer, want_serial)) = sid_issuer_serial {
        parsed_certs
            .iter()
            .find(|(_, c)| {
                c.tbs_certificate
                    .issuer
                    .to_der()
                    .ok()
                    .as_deref()
                    == Some(want_issuer)
                    && c.tbs_certificate
                        .serial_number
                        .to_der()
                        .ok()
                        .as_deref()
                        == Some(want_serial)
            })
            .map(|(der, c)| (*der, c))
            .ok_or_else(|| {
                ProtocolError::InvalidArgument(
                    "CMS CertificateSet does not contain certificate matching SignerInfo IssuerAndSerialNumber"
                        .to_owned(),
                )
            })?
    } else {
        (parsed_certs[0].0, &parsed_certs[0].1)
    };
    let has_wwdr_g3_intermediate = parsed_certs.iter().any(|(cder, c)| {
        *cder != signer_der
            && verify_x509_cert_signed_by(signer_der, cder)
            && c.tbs_certificate
                .subject
                .to_string()
                .contains("Worldwide Developer Relations")
    });

    let spki_der = cert
        .tbs_certificate
        .subject_public_key_info
        .to_der()
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("failed encoding cert SPKI: {e}"),
        })?;
    let pub_key = RsaPublicKey::from_public_key_der(&spki_der).map_err(|e| {
        ProtocolError::InvalidArgument(format!("failed extracting RSA public key from cert: {e}"))
    })?;

    // Inspect signedAttrs for messageDigest and Apple CDHashes.
    let mut found_digest: Option<Vec<u8>> = None;
    let mut has_apple_cdhashes_attr = false;
    let mut ap = sa_s;
    while ap < sa_e {
        let (atag, avs, ave, anext) = der_read_tlv(cms_der, ap)?;
        if atag == 0x30 {
            let (otag, ovs, ove, onext) = der_read_tlv(cms_der, avs)?;
            if otag == 0x06 {
                if let Ok(aoid) = ObjectIdentifier::from_bytes(&cms_der[ovs..ove]) {
                    if aoid == OID_MESSAGE_DIGEST && onext < ave {
                        let (stag, svs, _, _) = der_read_tlv(cms_der, onext)?;
                        if stag == 0x31 {
                            let (dtag, dvs, dve, _) = der_read_tlv(cms_der, svs)?;
                            if dtag == 0x04 {
                                found_digest = Some(cms_der[dvs..dve].to_vec());
                            }
                        }
                    } else if aoid == OID_APPLE_CDHASHES || aoid == OID_APPLE_CDHASHES2 {
                        has_apple_cdhashes_attr = true;
                    }
                }
            }
        }
        ap = anext;
    }

    let expected_cd_hash = sha256_bytes(code_directory_bytes);
    let actual_digest = found_digest.ok_or_else(|| {
        ProtocolError::InvalidArgument("CMS signedAttrs missing messageDigest".to_owned())
    })?;
    if actual_digest.as_slice() != expected_cd_hash.as_slice() {
        return Err(ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!(
                "CMS messageDigest mismatch: expected {}, got {}",
                hex_lower(&expected_cd_hash),
                hex_lower(&actual_digest)
            ),
        });
    }

    // Re-tag signedAttrs as EXPLICIT SET (`0x31`) and verify RSA PKCS#1 v1.5 SHA-256 signature.
    let signed_attrs_set = der_encode_tlv(0x31, &cms_der[sa_s..sa_e]);
    let verifying_key = VerifyingKey::<Sha256>::new(pub_key);
    let rsa_sig = RsaSignature::try_from(raw_sig).map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid RSA signature length/format: {e}"))
    })?;
    verifying_key
        .verify(&signed_attrs_set, &rsa_sig)
        .map_err(|e| ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!("CMS RSA signature verification failed: {e}"),
        })?;

    Ok(CmsVerifySummary {
        signer_subject: cert.tbs_certificate.subject.to_string(),
        message_digest_hex: hex_lower(&actual_digest),
        has_apple_cdhashes_attr,
        signature_valid: true,
        certificate_count,
        has_wwdr_g3_intermediate,
    })
}

// ============================================================================
// 5. Pure-Rust Mach-O `LC_CODE_SIGNATURE` Signer & Verifier + `.ipa` Resigner
// ============================================================================

/// Signing identity holding the RSA-2048 private key, X.509 development certificate DER,
/// optional intermediate CA certificates to embed in the CMS `CertificateSet`, and Team ID.
#[derive(Clone)]
pub struct SigningIdentity {
    pub private_key: RsaPrivateKey,
    pub certificate_der: Vec<u8>,
    pub intermediate_certs_der: Vec<Vec<u8>>,
    pub team_id: String,
}

impl fmt::Debug for SigningIdentity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SigningIdentity")
            .field("team_id", &self.team_id)
            .field("certificate_der_len", &self.certificate_der.len())
            .field(
                "intermediate_certs_count",
                &self.intermediate_certs_der.len(),
            )
            .finish_non_exhaustive()
    }
}

impl SigningIdentity {
    /// Attach intermediate CA certificates (e.g. user-supplied WWDR CA) to embed inside the
    /// CMS `SignedData` `CertificateSet`.
    pub fn with_intermediate_certs(mut self, intermediate_certs_der: Vec<Vec<u8>>) -> Self {
        self.intermediate_certs_der = intermediate_certs_der;
        self
    }

    /// Load a [`SigningIdentity`] from X.509 certificate PEM/DER bytes
    /// and RSA private key PEM/DER bytes (PKCS#8 or PKCS#1), verifying the certificate parses
    /// and its public key matches the private key.
    pub fn from_cert_and_key_bytes(
        cert_bytes: &[u8],
        key_bytes: &[u8],
        team_id: impl Into<String>,
    ) -> ProtocolResult<Self> {
        let cert_der = decode_pem_or_der_block(cert_bytes, "CERTIFICATE")?;
        let cert = Certificate::from_der(&cert_der).map_err(|e| {
            ProtocolError::InvalidArgument(format!("invalid X.509 signing certificate: {e}"))
        })?;
        let key_str = std::str::from_utf8(key_bytes).ok().map(str::trim);
        let private_key = if let Some(pem) = key_str.filter(|s| s.contains("-----BEGIN")) {
            RsaPrivateKey::from_pkcs8_pem(pem)
                .or_else(|_| RsaPrivateKey::from_pkcs1_pem(pem))
                .map_err(|e| {
                    ProtocolError::InvalidArgument(format!(
                        "failed to parse RSA private key PEM (PKCS#8 or PKCS#1): {e}"
                    ))
                })?
        } else {
            RsaPrivateKey::from_pkcs8_der(key_bytes)
                .or_else(|_| RsaPrivateKey::from_pkcs1_der(key_bytes))
                .map_err(|e| {
                    ProtocolError::InvalidArgument(format!(
                        "failed to parse RSA private key DER (PKCS#8 or PKCS#1): {e}"
                    ))
                })?
        };
        let cert_spki = cert
            .tbs_certificate
            .subject_public_key_info
            .to_der()
            .map_err(|e| ProtocolError::InvalidArgument(format!("invalid cert SPKI: {e}")))?;
        let cert_pub = RsaPublicKey::from_public_key_der(&cert_spki).map_err(|e| {
            ProtocolError::InvalidArgument(format!(
                "signing certificate is not an RSA public key: {e}"
            ))
        })?;
        if RsaPublicKey::from(&private_key) != cert_pub {
            return Err(ProtocolError::InvalidArgument(
                "RSA private key does not match the provided X.509 signing certificate".to_owned(),
            ));
        }
        Ok(Self {
            private_key,
            certificate_der: cert_der,
            intermediate_certs_der: Vec::new(),
            team_id: team_id.into(),
        })
    }

    /// Persist this signing certificate DER and PKCS#8 PEM private key atomically with `0600` permissions
    /// so subsequent `wda sign` / `wda install` runs can reuse the Apple Developer certificate without
    /// burning Apple's per-account certificate quota (`C1.3`).
    pub fn save_to_files(&self, cert_path: &Path, key_path: &Path) -> ProtocolResult<()> {
        let key_pem =
            self.private_key
                .to_pkcs8_pem(LineEnding::LF)
                .map_err(|e| ProtocolError::Service {
                    service: "wda_signer".to_owned(),
                    message: format!("failed to encode RSA private key to PKCS#8 PEM: {e}"),
                })?;
        write_file_0600_atomic(cert_path, &self.certificate_der)?;
        write_file_0600_atomic(key_path, key_pem.as_bytes())?;
        Ok(())
    }

    /// Load a previously cached certificate + private key pair if both files exist and match.
    pub fn load_from_files(
        cert_path: &Path,
        key_path: &Path,
        team_id: impl Into<String>,
    ) -> ProtocolResult<Option<Self>> {
        if !cert_path.is_file() || !key_path.is_file() {
            return Ok(None);
        }
        let cert_bytes = std::fs::read(cert_path)?;
        let key_bytes = std::fs::read(key_path)?;
        Ok(Some(Self::from_cert_and_key_bytes(
            &cert_bytes,
            &key_bytes,
            team_id,
        )?))
    }
}

fn decode_pem_or_der_block(raw: &[u8], expected_label: &str) -> ProtocolResult<Vec<u8>> {
    if let Ok(text) = std::str::from_utf8(raw) {
        let begin = format!("-----BEGIN {expected_label}-----");
        let end = format!("-----END {expected_label}-----");
        if let Some(start_idx) = text.find(&begin) {
            let body_start = start_idx + begin.len();
            if let Some(end_rel) = text[body_start..].find(&end) {
                let b64: String = text[body_start..body_start + end_rel]
                    .chars()
                    .filter(|c| !c.is_ascii_whitespace())
                    .collect();
                return BASE64_STD.decode(&b64).map_err(|e| {
                    ProtocolError::InvalidArgument(format!(
                        "invalid {expected_label} PEM base64: {e}"
                    ))
                });
            }
        }
    }
    Ok(raw.to_vec())
}

/// Extra bundle metadata hashed into `CS_CodeDirectory` special slots (`-1`, `-3`, `-5`, `-7`).
#[derive(Debug, Clone, Default)]
pub struct MachOSignOptions {
    pub identifier: String,
    pub info_plist_bytes: Option<Vec<u8>>,
    pub code_resources_bytes: Option<Vec<u8>>,
    pub entitlements: Option<plist::Dictionary>,
    pub is_main_executable: bool,
}

/// Verification report returned by [`verify_macho_code_signature`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MachOSignatureReport {
    pub is_universal: bool,
    pub slice_count: usize,
    pub identifier: String,
    pub team_id: Option<String>,
    pub code_limit: u32,
    pub code_slots_verified: usize,
    pub special_slots_present: Vec<i32>,
    pub has_xml_entitlements: bool,
    pub has_der_entitlements: bool,
    pub cms: CmsVerifySummary,
}

/// Pure-Rust Mach-O code signer supporting 64-bit (`MH_MAGIC_64`) and Universal (`FAT_MAGIC`) binaries.
#[derive(Debug, Clone)]
pub struct MachOSigner {
    identity: SigningIdentity,
}

impl MachOSigner {
    pub fn new(identity: SigningIdentity) -> Self {
        Self { identity }
    }

    /// Sign a 64-bit (`MH_MAGIC_64`) or Universal (`FAT_MAGIC` / `FAT_CIGAM`) Mach-O binary.
    pub fn sign_macho_bytes(
        &self,
        macho_bytes: &[u8],
        opts: &MachOSignOptions,
    ) -> ProtocolResult<Vec<u8>> {
        if macho_bytes.len() < 4 {
            return Err(ProtocolError::InvalidArgument(
                "Mach-O binary shorter than 4 bytes".to_owned(),
            ));
        }
        let magic_le = u32::from_le_bytes([
            macho_bytes[0],
            macho_bytes[1],
            macho_bytes[2],
            macho_bytes[3],
        ]);
        let magic_be = u32::from_be_bytes([
            macho_bytes[0],
            macho_bytes[1],
            macho_bytes[2],
            macho_bytes[3],
        ]);

        if magic_le == MH_MAGIC_64 {
            self.sign_macho64_slice(macho_bytes, opts)
        } else if magic_be == FAT_MAGIC || magic_le == FAT_CIGAM {
            self.sign_universal_fat(macho_bytes, opts)
        } else {
            Err(ProtocolError::Unsupported(format!(
                "unsupported Mach-O magic 0x{magic_le:08x} (expected 64-bit 0x{MH_MAGIC_64:08x} or FAT 0x{FAT_MAGIC:08x})"
            )))
        }
    }

    fn sign_universal_fat(
        &self,
        fat_bytes: &[u8],
        opts: &MachOSignOptions,
    ) -> ProtocolResult<Vec<u8>> {
        if fat_bytes.len() < 8 {
            return Err(ProtocolError::InvalidArgument(
                "truncated Universal FAT Mach-O header".to_owned(),
            ));
        }
        let nfat_arch =
            u32::from_be_bytes([fat_bytes[4], fat_bytes[5], fat_bytes[6], fat_bytes[7]]) as usize;
        if nfat_arch == 0 || 8 + nfat_arch * 20 > fat_bytes.len() {
            return Err(ProtocolError::InvalidArgument(
                "invalid Universal FAT Mach-O arch table".to_owned(),
            ));
        }

        struct FatSlice {
            cputype: u32,
            cpusubtype: u32,
            align: u32,
            signed_bytes: Vec<u8>,
        }

        let mut slices = Vec::with_capacity(nfat_arch);
        for i in 0..nfat_arch {
            let off = 8 + i * 20;
            let cputype = read_u32_be(fat_bytes, off)?;
            let cpusubtype = read_u32_be(fat_bytes, off + 4)?;
            let slice_offset = read_u32_be(fat_bytes, off + 8)? as usize;
            let slice_size = read_u32_be(fat_bytes, off + 12)? as usize;
            let align = read_u32_be(fat_bytes, off + 16)?;
            let slice_end = slice_offset.checked_add(slice_size).ok_or_else(|| {
                ProtocolError::InvalidArgument("FAT slice offset overflow".to_owned())
            })?;
            let raw_slice = fat_bytes.get(slice_offset..slice_end).ok_or_else(|| {
                ProtocolError::InvalidArgument("FAT slice extends past EOF".to_owned())
            })?;
            let signed_bytes = self.sign_macho64_slice(raw_slice, opts)?;
            slices.push(FatSlice {
                cputype,
                cpusubtype,
                align: align.min(16),
                signed_bytes,
            });
        }

        let mut header = Vec::with_capacity(8 + nfat_arch * 20);
        header.extend_from_slice(&FAT_MAGIC.to_be_bytes());
        header.extend_from_slice(&(nfat_arch as u32).to_be_bytes());

        let mut cursor = header.len() + nfat_arch * 20;
        let mut placements = Vec::with_capacity(nfat_arch);
        for s in &slices {
            let align_bytes = 1usize << s.align;
            cursor = align_up(cursor, align_bytes);
            placements.push((cursor, s.signed_bytes.len()));
            cursor += s.signed_bytes.len();
        }

        let mut out = vec![0u8; cursor];
        out[0..4].copy_from_slice(&FAT_MAGIC.to_be_bytes());
        out[4..8].copy_from_slice(&(nfat_arch as u32).to_be_bytes());
        for (i, (s, &(off, size))) in slices.iter().zip(placements.iter()).enumerate() {
            let entry = 8 + i * 20;
            out[entry..entry + 4].copy_from_slice(&s.cputype.to_be_bytes());
            out[entry + 4..entry + 8].copy_from_slice(&s.cpusubtype.to_be_bytes());
            out[entry + 8..entry + 12].copy_from_slice(&(off as u32).to_be_bytes());
            out[entry + 12..entry + 16].copy_from_slice(&(size as u32).to_be_bytes());
            out[entry + 16..entry + 20].copy_from_slice(&s.align.to_be_bytes());
            out[off..off + size].copy_from_slice(&s.signed_bytes);
        }
        Ok(out)
    }

    fn sign_macho64_slice(&self, raw: &[u8], opts: &MachOSignOptions) -> ProtocolResult<Vec<u8>> {
        if raw.len() < 32 {
            return Err(ProtocolError::InvalidArgument(
                "truncated 64-bit Mach-O header".to_owned(),
            ));
        }
        let magic = read_u32_le(raw, 0)?;
        if magic != MH_MAGIC_64 {
            return Err(ProtocolError::InvalidArgument(format!(
                "expected MH_MAGIC_64 (0x{MH_MAGIC_64:08x}), got 0x{magic:08x}"
            )));
        }
        let filetype = read_u32_le(raw, 12)?;
        let ncmds = read_u32_le(raw, 16)? as usize;
        let sizeofcmds = read_u32_le(raw, 20)? as usize;
        if 32 + sizeofcmds > raw.len() {
            return Err(ProtocolError::InvalidArgument(
                "Mach-O load commands extend past EOF".to_owned(),
            ));
        }

        let mut linkedit_cmd_off: Option<usize> = None;
        let mut linkedit_fileoff: u64 = 0;
        let mut text_fileoff: u64 = 0;
        let mut text_filesize: u64 = 0;
        let mut existing_cs_cmd_off: Option<usize> = None;
        let mut existing_cs_dataoff: Option<usize> = None;
        let mut earliest_section_off: usize = raw.len();

        let mut cursor = 32usize;
        for _ in 0..ncmds {
            if cursor + 8 > 32 + sizeofcmds {
                return Err(ProtocolError::InvalidArgument(
                    "truncated Mach-O load command".to_owned(),
                ));
            }
            let cmd = read_u32_le(raw, cursor)?;
            let cmdsize = read_u32_le(raw, cursor + 4)? as usize;
            if cmdsize < 8 || cursor + cmdsize > 32 + sizeofcmds {
                return Err(ProtocolError::InvalidArgument(
                    "invalid Mach-O load command size".to_owned(),
                ));
            }
            if cmd == LC_SEGMENT_64 && cmdsize >= 72 {
                let segname = segname_str(&raw[cursor + 8..cursor + 24]);
                let fileoff = read_u64_le(raw, cursor + 40)?;
                let filesize = read_u64_le(raw, cursor + 48)?;
                let nsects = read_u32_le(raw, cursor + 64)? as usize;
                for s in 0..nsects {
                    let sect_off = cursor + 72 + s * 80;
                    if sect_off + 80 <= cursor + cmdsize {
                        let offset = read_u32_le(raw, sect_off + 48)? as usize;
                        if offset > 0 && offset < earliest_section_off {
                            earliest_section_off = offset;
                        }
                    }
                }
                if segname == "__LINKEDIT" {
                    linkedit_cmd_off = Some(cursor);
                    linkedit_fileoff = fileoff;
                } else if segname == "__TEXT" {
                    text_fileoff = fileoff;
                    text_filesize = filesize;
                }
            } else if cmd == LC_CODE_SIGNATURE && cmdsize >= 16 {
                existing_cs_cmd_off = Some(cursor);
                existing_cs_dataoff = Some(read_u32_le(raw, cursor + 8)? as usize);
            }
            cursor += cmdsize;
        }

        let linkedit_off = linkedit_cmd_off.ok_or_else(|| {
            ProtocolError::InvalidArgument(
                "Mach-O binary missing __LINKEDIT LC_SEGMENT_64".to_owned(),
            )
        })?;

        // Build base image truncated before any prior LC_CODE_SIGNATURE data.
        let mut buf = if let Some(old_dataoff) = existing_cs_dataoff {
            if old_dataoff <= raw.len() && old_dataoff >= 32 + sizeofcmds {
                raw[..old_dataoff].to_vec()
            } else {
                raw.to_vec()
            }
        } else {
            raw.to_vec()
        };

        // Ensure LC_CODE_SIGNATURE command exists (append 16 bytes into header padding if missing).
        let cs_cmd_off = if let Some(off) = existing_cs_cmd_off {
            off
        } else {
            let new_cmd_off = 32 + sizeofcmds;
            if new_cmd_off + 16 > earliest_section_off {
                return Err(ProtocolError::InvalidArgument(
                    "insufficient Mach-O header padding to insert LC_CODE_SIGNATURE".to_owned(),
                ));
            }
            write_u32_le(&mut buf, 16, (ncmds + 1) as u32);
            write_u32_le(&mut buf, 20, (sizeofcmds + 16) as u32);
            write_u32_le(&mut buf, new_cmd_off, LC_CODE_SIGNATURE);
            write_u32_le(&mut buf, new_cmd_off + 4, 16);
            write_u32_le(&mut buf, new_cmd_off + 8, 0);
            write_u32_le(&mut buf, new_cmd_off + 12, 0);
            new_cmd_off
        };

        // Align code_limit to 16 bytes (standard Apple codesign alignment).
        let aligned_len = align_up(buf.len(), 16);
        buf.resize(aligned_len, 0);
        let code_limit = buf.len();

        // Build static companion blobs (Requirements, XML Entitlements, DER Entitlements).
        let requirements_blob = build_empty_requirements_blob();
        let xml_entitlements_blob = if let Some(ent) = &opts.entitlements {
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(ent.clone()))?;
            Some(wrap_cs_blob(CSMAGIC_EMBEDDED_ENTITLEMENTS, &xml))
        } else {
            None
        };
        let der_entitlements_blob = if let Some(ent) = &opts.entitlements {
            let der_bytes = encode_entitlements_der(ent)?;
            Some(wrap_cs_blob(CSMAGIC_EMBEDDED_DER_ENTITLEMENTS, &der_bytes))
        } else {
            None
        };

        let is_main = opts.is_main_executable || filetype == MH_EXECUTE;
        let exec_seg_flags = if is_main { CS_EXECSEG_MAIN_BINARY } else { 0 };

        // Two-pass size calculation: first build with current header bytes to get exact superblob
        // size, patch LC_CODE_SIGNATURE & __LINKEDIT into page 0, then recompute CodeDirectory +
        // CMS signature over the FINAL Mach-O header bytes!
        let dry_superblob = self.assemble_superblob(
            &buf,
            opts,
            &requirements_blob,
            xml_entitlements_blob.as_deref(),
            der_entitlements_blob.as_deref(),
            text_fileoff,
            text_filesize,
            exec_seg_flags,
        )?;
        let sig_size = dry_superblob.len();

        // Patch LC_CODE_SIGNATURE (dataoff, datasize) & __LINKEDIT (filesize, vmsize).
        write_u32_le(&mut buf, cs_cmd_off + 8, code_limit as u32);
        write_u32_le(&mut buf, cs_cmd_off + 12, sig_size as u32);

        let new_file_end = (code_limit + sig_size) as u64;
        let new_linkedit_filesize = new_file_end.saturating_sub(linkedit_fileoff);
        let new_linkedit_vmsize = align_up_u64(new_linkedit_filesize, CS_PAGE_SIZE as u64);
        write_u64_le(&mut buf, linkedit_off + 32, new_linkedit_vmsize); // vmsize
        write_u64_le(&mut buf, linkedit_off + 48, new_linkedit_filesize); // filesize

        // Second pass: hash final Mach-O bytes (including patched header in page 0) and sign!
        let mut final_superblob = self.assemble_superblob(
            &buf,
            opts,
            &requirements_blob,
            xml_entitlements_blob.as_deref(),
            der_entitlements_blob.as_deref(),
            text_fileoff,
            text_filesize,
            exec_seg_flags,
        )?;
        // In case DER length changed by 1-2 bytes, normalize sizes seamlessly.
        if final_superblob.len() != sig_size {
            let exact_size = final_superblob.len();
            write_u32_le(&mut buf, cs_cmd_off + 12, exact_size as u32);
            let new_end = (code_limit + exact_size) as u64;
            let new_fs = new_end.saturating_sub(linkedit_fileoff);
            write_u64_le(
                &mut buf,
                linkedit_off + 32,
                align_up_u64(new_fs, CS_PAGE_SIZE as u64),
            );
            write_u64_le(&mut buf, linkedit_off + 48, new_fs);
            final_superblob = self.assemble_superblob(
                &buf,
                opts,
                &requirements_blob,
                xml_entitlements_blob.as_deref(),
                der_entitlements_blob.as_deref(),
                text_fileoff,
                text_filesize,
                exec_seg_flags,
            )?;
        }

        buf.extend_from_slice(&final_superblob);
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn assemble_superblob(
        &self,
        code_bytes: &[u8],
        opts: &MachOSignOptions,
        requirements_blob: &[u8],
        xml_entitlements_blob: Option<&[u8]>,
        der_entitlements_blob: Option<&[u8]>,
        exec_seg_base: u64,
        exec_seg_limit: u64,
        exec_seg_flags: u64,
    ) -> ProtocolResult<Vec<u8>> {
        let code_dir = build_code_directory(
            code_bytes,
            &opts.identifier,
            Some(&self.identity.team_id),
            opts.info_plist_bytes.as_deref(),
            requirements_blob,
            opts.code_resources_bytes.as_deref(),
            xml_entitlements_blob,
            der_entitlements_blob,
            exec_seg_base,
            exec_seg_limit,
            exec_seg_flags,
        )?;

        let inter_refs: Vec<&[u8]> = self
            .identity
            .intermediate_certs_der
            .iter()
            .map(Vec::as_slice)
            .collect();
        let cms_der = build_cms_signed_data_with_chain(
            &self.identity.private_key,
            &self.identity.certificate_der,
            &inter_refs,
            &code_dir,
        )?;
        let cms_blob = wrap_cs_blob(CSMAGIC_BLOBWRAPPER, &cms_der);

        let mut blobs: Vec<(u32, Vec<u8>)> = vec![
            (CSSLOT_CODEDIRECTORY, code_dir),
            (CSSLOT_REQUIREMENTS, requirements_blob.to_vec()),
        ];
        if let Some(xml_ent) = xml_entitlements_blob {
            blobs.push((CSSLOT_ENTITLEMENTS, xml_ent.to_vec()));
        }
        if let Some(der_ent) = der_entitlements_blob {
            blobs.push((CSSLOT_DER_ENTITLEMENTS, der_ent.to_vec()));
        }
        blobs.push((CSSLOT_SIGNATURESLOT, cms_blob));

        // CS_SuperBlob header: magic (4) + length (4) + count (4) + count * (type (4) + offset (4))
        let header_size = 12 + blobs.len() * 8;
        let total_len: usize = header_size + blobs.iter().map(|(_, b)| b.len()).sum::<usize>();
        let mut out = Vec::with_capacity(total_len);
        out.extend_from_slice(&CSMAGIC_EMBEDDED_SIGNATURE.to_be_bytes());
        out.extend_from_slice(&(total_len as u32).to_be_bytes());
        out.extend_from_slice(&(blobs.len() as u32).to_be_bytes());

        let mut offset = header_size;
        for (slot_type, blob) in &blobs {
            out.extend_from_slice(&slot_type.to_be_bytes());
            out.extend_from_slice(&(offset as u32).to_be_bytes());
            offset += blob.len();
        }
        for (_, blob) in &blobs {
            out.extend_from_slice(blob);
        }
        Ok(out)
    }
}

fn wrap_cs_blob(magic: u32, payload: &[u8]) -> Vec<u8> {
    let total_len = (8 + payload.len()) as u32;
    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(&magic.to_be_bytes());
    out.extend_from_slice(&total_len.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

fn build_empty_requirements_blob() -> Vec<u8> {
    // CS_SuperBlob (CSMAGIC_REQUIREMENTS = 0xfade0c01, length = 12, count = 0)
    let mut out = Vec::with_capacity(12);
    out.extend_from_slice(&CSMAGIC_REQUIREMENTS.to_be_bytes());
    out.extend_from_slice(&12u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());
    out
}

#[allow(clippy::too_many_arguments)]
fn build_code_directory(
    code_bytes: &[u8],
    identifier: &str,
    team_id: Option<&str>,
    info_plist_bytes: Option<&[u8]>,
    requirements_blob: &[u8],
    code_resources_bytes: Option<&[u8]>,
    xml_entitlements_blob: Option<&[u8]>,
    der_entitlements_blob: Option<&[u8]>,
    exec_seg_base: u64,
    exec_seg_limit: u64,
    exec_seg_flags: u64,
) -> ProtocolResult<Vec<u8>> {
    let ident_bytes = if identifier.is_empty() {
        b"com.agent-iphone.signed".as_slice()
    } else {
        identifier.as_bytes()
    };
    let team_bytes = team_id.filter(|t| !t.is_empty()).map(str::as_bytes);

    let n_special_slots: usize = if der_entitlements_blob.is_some() {
        7
    } else if xml_entitlements_blob.is_some() {
        5
    } else if code_resources_bytes.is_some() {
        3
    } else {
        2
    };
    let n_code_slots = code_bytes.len().div_ceil(CS_PAGE_SIZE);

    // CS_CodeDirectory v0x20400 fixed header size = 88 bytes:
    // magic(4) length(4) version(4) flags(4) hashOffset(4) identOffset(4)
    // nSpecialSlots(4) nCodeSlots(4) codeLimit(4) hashSize(1) hashType(1)
    // platform(1) pageSize(1) spare2(4) scatterOffset(4) teamOffset(4)
    // spare3(4) codeLimit64(8) execSegBase(8) execSegLimit(8) execSegFlags(8)
    let fixed_header_len = 88usize;
    let ident_offset = fixed_header_len;
    let mut cursor = ident_offset + ident_bytes.len() + 1;

    let team_offset = if let Some(tb) = team_bytes {
        let off = cursor;
        cursor += tb.len() + 1;
        off
    } else {
        0
    };

    let special_hashes_start = cursor;
    let hash_offset = special_hashes_start + n_special_slots * (CS_HASH_SIZE_SHA256 as usize);
    let total_len = hash_offset + n_code_slots * (CS_HASH_SIZE_SHA256 as usize);

    let mut out = Vec::with_capacity(total_len);
    out.extend_from_slice(&CSMAGIC_CODEDIRECTORY.to_be_bytes());
    out.extend_from_slice(&(total_len as u32).to_be_bytes());
    out.extend_from_slice(&CS_CODEDIRECTORY_VERSION.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // flags
    out.extend_from_slice(&(hash_offset as u32).to_be_bytes());
    out.extend_from_slice(&(ident_offset as u32).to_be_bytes());
    out.extend_from_slice(&(n_special_slots as u32).to_be_bytes());
    out.extend_from_slice(&(n_code_slots as u32).to_be_bytes());
    out.extend_from_slice(&(code_bytes.len() as u32).to_be_bytes());
    out.push(CS_HASH_SIZE_SHA256);
    out.push(CS_HASHTYPE_SHA256);
    out.push(0u8); // platform
    out.push(CS_PAGE_SHIFT);
    out.extend_from_slice(&0u32.to_be_bytes()); // spare2
    out.extend_from_slice(&0u32.to_be_bytes()); // scatterOffset
    out.extend_from_slice(&(team_offset as u32).to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes()); // spare3
    out.extend_from_slice(&0u64.to_be_bytes()); // codeLimit64 (0 => use 32-bit codeLimit)
    out.extend_from_slice(&exec_seg_base.to_be_bytes());
    out.extend_from_slice(&exec_seg_limit.to_be_bytes());
    out.extend_from_slice(&exec_seg_flags.to_be_bytes());
    debug_assert_eq!(out.len(), fixed_header_len);

    out.extend_from_slice(ident_bytes);
    out.push(0);
    if let Some(tb) = team_bytes {
        out.extend_from_slice(tb);
        out.push(0);
    }

    // Special slots stored from -nSpecialSlots .. -1 immediately preceding hashOffset.
    for slot_idx in (1..=n_special_slots).rev() {
        let digest = match slot_idx as u32 {
            CSSLOT_INFOSLOT => info_plist_bytes.map(sha256_bytes).unwrap_or([0u8; 32]),
            CSSLOT_REQUIREMENTS => sha256_bytes(requirements_blob),
            CSSLOT_RESOURCEDIR => code_resources_bytes.map(sha256_bytes).unwrap_or([0u8; 32]),
            CSSLOT_ENTITLEMENTS => xml_entitlements_blob.map(sha256_bytes).unwrap_or([0u8; 32]),
            CSSLOT_DER_ENTITLEMENTS => der_entitlements_blob.map(sha256_bytes).unwrap_or([0u8; 32]),
            _ => [0u8; 32],
        };
        out.extend_from_slice(&digest);
    }

    // 4096-byte code page SHA-256 digests.
    for chunk in code_bytes.chunks(CS_PAGE_SIZE) {
        out.extend_from_slice(&sha256_bytes(chunk));
    }

    debug_assert_eq!(out.len(), total_len);
    Ok(out)
}

/// Verify a signed 64-bit (`MH_MAGIC_64`) or Universal (`FAT_MAGIC`) Mach-O binary's
/// `LC_CODE_SIGNATURE`: magic, load commands, special slots, every 4096-byte SHA-256 code page
/// hash, and the RSA RFC 5652 CMS `SignedData` signature.
pub fn verify_macho_code_signature(macho_bytes: &[u8]) -> ProtocolResult<MachOSignatureReport> {
    if macho_bytes.len() < 8 {
        return Err(ProtocolError::InvalidArgument(
            "Mach-O binary too short".to_owned(),
        ));
    }
    let magic_le = read_u32_le(macho_bytes, 0)?;
    let magic_be = read_u32_be(macho_bytes, 0)?;

    if magic_le == MH_MAGIC_64 {
        return verify_macho64_slice(macho_bytes, false, 1);
    }

    if magic_be == FAT_MAGIC || magic_le == FAT_CIGAM {
        let nfat_arch = read_u32_be(macho_bytes, 4)? as usize;
        if nfat_arch == 0 || 8 + nfat_arch * 20 > macho_bytes.len() {
            return Err(ProtocolError::InvalidArgument(
                "invalid Universal FAT header".to_owned(),
            ));
        }
        let mut first_report: Option<MachOSignatureReport> = None;
        for i in 0..nfat_arch {
            let off = 8 + i * 20;
            let slice_off = read_u32_be(macho_bytes, off + 8)? as usize;
            let slice_size = read_u32_be(macho_bytes, off + 12)? as usize;
            let slice = macho_bytes
                .get(slice_off..slice_off + slice_size)
                .ok_or_else(|| {
                    ProtocolError::InvalidArgument("FAT slice out of bounds".to_owned())
                })?;
            let rep = verify_macho64_slice(slice, true, nfat_arch)?;
            if first_report.is_none() {
                first_report = Some(rep);
            }
        }
        return first_report.ok_or_else(|| {
            ProtocolError::InvalidArgument("FAT Mach-O contains no slices".to_owned())
        });
    }

    Err(ProtocolError::InvalidArgument(format!(
        "unrecognized Mach-O magic 0x{magic_le:08x}"
    )))
}

fn verify_macho64_slice(
    raw: &[u8],
    is_universal: bool,
    slice_count: usize,
) -> ProtocolResult<MachOSignatureReport> {
    if raw.len() < 32 || read_u32_le(raw, 0)? != MH_MAGIC_64 {
        return Err(ProtocolError::InvalidArgument(
            "not a valid 64-bit Mach-O slice".to_owned(),
        ));
    }
    let ncmds = read_u32_le(raw, 16)? as usize;
    let sizeofcmds = read_u32_le(raw, 20)? as usize;
    let mut cursor = 32usize;
    let mut cs_range: Option<(usize, usize)> = None;
    for _ in 0..ncmds {
        if cursor + 8 > 32 + sizeofcmds {
            return Err(ProtocolError::InvalidArgument(
                "truncated Mach-O load commands".to_owned(),
            ));
        }
        let cmd = read_u32_le(raw, cursor)?;
        let cmdsize = read_u32_le(raw, cursor + 4)? as usize;
        if cmd == LC_CODE_SIGNATURE && cmdsize >= 16 {
            let dataoff = read_u32_le(raw, cursor + 8)? as usize;
            let datasize = read_u32_le(raw, cursor + 12)? as usize;
            cs_range = Some((dataoff, datasize));
        }
        cursor += cmdsize;
    }

    let (cs_off, cs_size) = cs_range.ok_or_else(|| {
        ProtocolError::InvalidArgument("Mach-O binary missing LC_CODE_SIGNATURE".to_owned())
    })?;
    let sb = raw.get(cs_off..cs_off + cs_size).ok_or_else(|| {
        ProtocolError::InvalidArgument("LC_CODE_SIGNATURE extends past EOF".to_owned())
    })?;

    if sb.len() < 12 || read_u32_be(sb, 0)? != CSMAGIC_EMBEDDED_SIGNATURE {
        return Err(ProtocolError::InvalidArgument(
            "invalid CS_SuperBlob magic".to_owned(),
        ));
    }
    let sb_len = read_u32_be(sb, 4)? as usize;
    let count = read_u32_be(sb, 8)? as usize;
    if sb_len > sb.len() || 12 + count * 8 > sb_len {
        return Err(ProtocolError::InvalidArgument(
            "truncated CS_SuperBlob index".to_owned(),
        ));
    }

    let mut blobs: BTreeMap<u32, &[u8]> = BTreeMap::new();
    for i in 0..count {
        let slot_type = read_u32_be(sb, 12 + i * 8)?;
        let blob_off = read_u32_be(sb, 12 + i * 8 + 4)? as usize;
        if blob_off + 8 > sb_len {
            return Err(ProtocolError::InvalidArgument(
                "CS_SuperBlob entry offset out of bounds".to_owned(),
            ));
        }
        let blob_len = read_u32_be(sb, blob_off + 4)? as usize;
        let blob = sb.get(blob_off..blob_off + blob_len).ok_or_else(|| {
            ProtocolError::InvalidArgument("CS_SuperBlob child blob out of bounds".to_owned())
        })?;
        blobs.insert(slot_type, blob);
    }

    let cd = blobs.get(&CSSLOT_CODEDIRECTORY).copied().ok_or_else(|| {
        ProtocolError::InvalidArgument("CS_SuperBlob missing CS_CodeDirectory".to_owned())
    })?;
    if cd.len() < 44 || read_u32_be(cd, 0)? != CSMAGIC_CODEDIRECTORY {
        return Err(ProtocolError::InvalidArgument(
            "invalid CS_CodeDirectory magic".to_owned(),
        ));
    }

    let hash_offset = read_u32_be(cd, 16)? as usize;
    let ident_offset = read_u32_be(cd, 20)? as usize;
    let n_special_slots = read_u32_be(cd, 24)? as usize;
    let n_code_slots = read_u32_be(cd, 28)? as usize;
    let code_limit = read_u32_be(cd, 32)?;
    let hash_size = cd[36] as usize;
    let hash_type = cd[37];
    let page_shift = cd[39];
    let team_offset = if cd.len() >= 52 {
        read_u32_be(cd, 48)? as usize
    } else {
        0
    };

    if hash_type != CS_HASHTYPE_SHA256 || hash_size != CS_HASH_SIZE_SHA256 as usize {
        return Err(ProtocolError::Unsupported(format!(
            "unsupported CodeDirectory hash type={hash_type}, size={hash_size}"
        )));
    }
    if !(12..=16).contains(&page_shift) {
        return Err(ProtocolError::InvalidArgument(format!(
            "invalid CodeDirectory pageSize shift {page_shift} (expected 12..=16)"
        )));
    }
    let page_size = 1usize << page_shift;
    let identifier = read_cstr(cd, ident_offset)?;
    let team_id = if team_offset > 0 {
        Some(read_cstr(cd, team_offset)?)
    } else {
        None
    };

    // Verify special slots present against sibling blobs in CS_SuperBlob.
    let mut special_slots_present = Vec::new();
    for slot_num in 1..=n_special_slots {
        let off = hash_offset
            .checked_sub(slot_num * hash_size)
            .ok_or_else(|| {
                ProtocolError::InvalidArgument(
                    "CodeDirectory special slot offset underflow".to_owned(),
                )
            })?;
        let slot_hash = cd.get(off..off + hash_size).ok_or_else(|| {
            ProtocolError::InvalidArgument("CodeDirectory special slot out of bounds".to_owned())
        })?;
        if slot_hash.iter().any(|&b| b != 0) {
            special_slots_present.push(-(slot_num as i32));
            let expected_blob = match slot_num as u32 {
                CSSLOT_REQUIREMENTS => blobs.get(&CSSLOT_REQUIREMENTS).copied(),
                CSSLOT_ENTITLEMENTS => blobs.get(&CSSLOT_ENTITLEMENTS).copied(),
                CSSLOT_DER_ENTITLEMENTS => blobs.get(&CSSLOT_DER_ENTITLEMENTS).copied(),
                _ => None,
            };
            if let Some(blob) = expected_blob {
                let actual = sha256_bytes(blob);
                if actual.as_slice() != slot_hash {
                    return Err(ProtocolError::Service {
                        service: "wda_signer".to_owned(),
                        message: format!("special slot -{slot_num} SHA-256 mismatch"),
                    });
                }
            }
        }
    }

    // Verify every 4096-byte code page SHA-256 hash up to code_limit.
    let code_slice = raw.get(..code_limit as usize).ok_or_else(|| {
        ProtocolError::InvalidArgument("CodeDirectory codeLimit exceeds binary length".to_owned())
    })?;
    let expected_slots = code_slice.len().div_ceil(page_size);
    if n_code_slots != expected_slots {
        return Err(ProtocolError::Service {
            service: "wda_signer".to_owned(),
            message: format!(
                "CodeDirectory nCodeSlots mismatch: expected {expected_slots}, got {n_code_slots}"
            ),
        });
    }
    for (page_idx, chunk) in code_slice.chunks(page_size).enumerate() {
        let off = hash_offset + page_idx * hash_size;
        let expected_hash = cd.get(off..off + hash_size).ok_or_else(|| {
            ProtocolError::InvalidArgument("CodeDirectory code slot out of bounds".to_owned())
        })?;
        let actual = sha256_bytes(chunk);
        if actual.as_slice() != expected_hash {
            return Err(ProtocolError::Service {
                service: "wda_signer".to_owned(),
                message: format!(
                    "Mach-O code page {page_idx} SHA-256 mismatch (tampering detected!)"
                ),
            });
        }
    }

    // Verify CMS signature blob (`0xfade0b01`).
    let cms_blob = blobs.get(&CSSLOT_SIGNATURESLOT).copied().ok_or_else(|| {
        ProtocolError::InvalidArgument("CS_SuperBlob missing CMS signature slot".to_owned())
    })?;
    if cms_blob.len() < 8 || read_u32_be(cms_blob, 0)? != CSMAGIC_BLOBWRAPPER {
        return Err(ProtocolError::InvalidArgument(
            "invalid CMS blob wrapper magic".to_owned(),
        ));
    }
    let cms_summary = verify_cms_signed_data(&cms_blob[8..], cd)?;

    Ok(MachOSignatureReport {
        is_universal,
        slice_count,
        identifier,
        team_id,
        code_limit,
        code_slots_verified: n_code_slots,
        special_slots_present,
        has_xml_entitlements: blobs.contains_key(&CSSLOT_ENTITLEMENTS),
        has_der_entitlements: blobs.contains_key(&CSSLOT_DER_ENTITLEMENTS),
        cms: cms_summary,
    })
}

/// Generate `_CodeSignature/CodeResources` XML plist (`files` SHA-1 + `files2` SHA-1 & SHA-256)
/// for all bundle resources inside `bundle_dir`.
pub fn generate_code_resources_plist(
    bundle_dir: &Path,
    main_executable_rel: &str,
) -> ProtocolResult<Vec<u8>> {
    let mut files_dict = plist::Dictionary::new();
    let mut files2_dict = plist::Dictionary::new();
    let mut rel_paths = Vec::new();
    collect_relative_files(bundle_dir, bundle_dir, &mut rel_paths)?;
    rel_paths.sort();

    for rel in rel_paths {
        if rel == "Info.plist"
            || rel == main_executable_rel
            || rel.starts_with("_CodeSignature/")
            || rel == "CodeResources"
        {
            continue;
        }
        let full_path = bundle_dir.join(&rel);
        let bytes = std::fs::read(&full_path)?;
        let sha1 = sha1_bytes(&bytes).to_vec();
        let sha256 = sha256_bytes(&bytes).to_vec();

        files_dict.insert(rel.clone(), plist::Value::Data(sha1.clone()));
        let mut entry2 = plist::Dictionary::new();
        entry2.insert("hash".into(), plist::Value::Data(sha1));
        entry2.insert("hash2".into(), plist::Value::Data(sha256));
        files2_dict.insert(rel, plist::Value::Dictionary(entry2));
    }

    let mut rules = plist::Dictionary::new();
    rules.insert("^.*".into(), plist::Value::Boolean(true));
    let mut rules2 = plist::Dictionary::new();
    rules2.insert("^.*".into(), plist::Value::Boolean(true));

    let mut root = plist::Dictionary::new();
    root.insert("files".into(), plist::Value::Dictionary(files_dict));
    root.insert("files2".into(), plist::Value::Dictionary(files2_dict));
    root.insert("rules".into(), plist::Value::Dictionary(rules));
    root.insert("rules2".into(), plist::Value::Dictionary(rules2));

    let mut xml = Vec::new();
    plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(root))?;
    Ok(xml)
}

fn collect_relative_files(root: &Path, dir: &Path, out: &mut Vec<String>) -> ProtocolResult<()> {
    let mut entries: Vec<std::fs::DirEntry> =
        std::fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        let meta = entry.metadata()?;
        if meta.is_dir() {
            collect_relative_files(root, &path, out)?;
        } else if meta.is_file() {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| ProtocolError::InvalidArgument(e.to_string()))?;
            let rel_str = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push(rel_str);
        }
    }
    Ok(())
}

/// Pure-Rust ZIP unpacker extracting an `.ipa` archive into `dest_dir` with zip-slip protection.
/// Returns the discovered `Payload/<App>.app` directory path.
pub fn unpack_ipa_bytes_to_dir(ipa_bytes: &[u8], dest_dir: &Path) -> ProtocolResult<PathBuf> {
    if ipa_bytes.len() < 22 {
        return Err(ProtocolError::InvalidArgument(
            "IPA archive is too small to be a valid ZIP file".to_owned(),
        ));
    }

    let scan_start = ipa_bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (scan_start..=ipa_bytes.len() - 22).rev() {
        if read_u32_le(ipa_bytes, pos)? == ZIP_EOCD_SIG {
            let comment_len = read_u16_le(ipa_bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == ipa_bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| {
        ProtocolError::InvalidArgument("IPA archive missing ZIP EOCD record".to_owned())
    })?;

    let total_entries = read_u16_le(ipa_bytes, eocd + 10)? as usize;
    let cd_size = read_u32_le(ipa_bytes, eocd + 12)? as usize;
    let cd_offset = read_u32_le(ipa_bytes, eocd + 16)? as usize;
    let cd_end = cd_offset.checked_add(cd_size).ok_or_else(|| {
        ProtocolError::InvalidArgument("ZIP central directory overflow".to_owned())
    })?;
    if cd_end > ipa_bytes.len() {
        return Err(ProtocolError::InvalidArgument(
            "ZIP central directory extends past EOF".to_owned(),
        ));
    }

    const MAX_IPA_ENTRY_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;
    const MAX_IPA_TOTAL_DECOMPRESSED_BYTES: u64 = 512 * 1024 * 1024;
    let mut total_decompressed: u64 = 0;

    std::fs::create_dir_all(dest_dir)?;
    let mut cursor = cd_offset;
    for _ in 0..total_entries {
        if cursor + 46 > cd_end {
            break;
        }
        if read_u32_le(ipa_bytes, cursor)? != ZIP_CENTRAL_HEADER_SIG {
            return Err(ProtocolError::InvalidArgument(
                "invalid ZIP central directory signature".to_owned(),
            ));
        }
        let method = read_u16_le(ipa_bytes, cursor + 10)?;
        let expected_crc = read_u32_le(ipa_bytes, cursor + 16)?;
        let compressed_size = read_u32_le(ipa_bytes, cursor + 20)? as usize;
        let name_len = read_u16_le(ipa_bytes, cursor + 28)? as usize;
        let extra_len = read_u16_le(ipa_bytes, cursor + 30)? as usize;
        let comment_len = read_u16_le(ipa_bytes, cursor + 32)? as usize;
        let external_attrs = read_u32_le(ipa_bytes, cursor + 38)?;
        let local_off = read_u32_le(ipa_bytes, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        if name_end > cd_end {
            return Err(ProtocolError::InvalidArgument(
                "truncated ZIP filename".to_owned(),
            ));
        }
        let raw_name = String::from_utf8_lossy(&ipa_bytes[name_start..name_end]).into_owned();
        cursor = name_end + extra_len + comment_len;

        // Zip-slip path traversal validation.
        let rel = Path::new(&raw_name);
        let mut clean_rel = PathBuf::new();
        for comp in rel.components() {
            match comp {
                Component::Normal(p) => clean_rel.push(p),
                Component::CurDir => {}
                Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                    return Err(ProtocolError::InvalidArgument(format!(
                        "unsafe ZIP entry path rejected: '{raw_name}'"
                    )));
                }
            }
        }
        if clean_rel.as_os_str().is_empty() {
            continue;
        }
        let out_path = dest_dir.join(&clean_rel);

        if raw_name.ends_with('/') {
            std::fs::create_dir_all(&out_path)?;
            continue;
        }

        if local_off + 30 > ipa_bytes.len()
            || read_u32_le(ipa_bytes, local_off)? != ZIP_LOCAL_HEADER_SIG
        {
            return Err(ProtocolError::InvalidArgument(format!(
                "invalid ZIP local file header for '{raw_name}'"
            )));
        }
        let local_name_len = read_u16_le(ipa_bytes, local_off + 26)? as usize;
        let local_extra_len = read_u16_le(ipa_bytes, local_off + 28)? as usize;
        let data_start = local_off + 30 + local_name_len + local_extra_len;
        let data_end = data_start.checked_add(compressed_size).ok_or_else(|| {
            ProtocolError::InvalidArgument("ZIP entry data offset overflow".to_owned())
        })?;
        let compressed = ipa_bytes.get(data_start..data_end).ok_or_else(|| {
            ProtocolError::InvalidArgument(format!("truncated ZIP entry '{raw_name}'"))
        })?;

        let raw = match method {
            ZIP_METHOD_STORED => {
                if (compressed.len() as u64) > MAX_IPA_ENTRY_DECOMPRESSED_BYTES {
                    return Err(ProtocolError::InvalidArgument(format!(
                        "ZIP entry '{raw_name}' exceeds maximum decompressed entry size"
                    )));
                }
                compressed.to_vec()
            }
            ZIP_METHOD_DEFLATE => {
                let dec = DeflateDecoder::new(compressed);
                let mut limited = dec.take(MAX_IPA_ENTRY_DECOMPRESSED_BYTES + 1);
                let mut buf = Vec::new();
                limited.read_to_end(&mut buf)?;
                if (buf.len() as u64) > MAX_IPA_ENTRY_DECOMPRESSED_BYTES {
                    return Err(ProtocolError::InvalidArgument(format!(
                        "ZIP entry '{raw_name}' exceeds maximum decompressed entry size (zip-bomb guard)"
                    )));
                }
                buf
            }
            other => {
                return Err(ProtocolError::Unsupported(format!(
                    "unsupported ZIP compression method {other} for '{raw_name}'"
                )));
            }
        };
        total_decompressed = total_decompressed
            .checked_add(raw.len() as u64)
            .ok_or_else(|| ProtocolError::InvalidArgument("IPA total size overflow".to_owned()))?;
        if total_decompressed > MAX_IPA_TOTAL_DECOMPRESSED_BYTES {
            return Err(ProtocolError::InvalidArgument(
                "IPA archive exceeds maximum total decompressed size (zip-bomb guard)".to_owned(),
            ));
        }

        let mut hasher = Crc32Hasher::new();
        hasher.update(&raw);
        let actual_crc = hasher.finalize();
        if actual_crc != expected_crc {
            return Err(ProtocolError::InvalidArgument(format!(
                "CRC-32 mismatch for '{raw_name}': expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            )));
        }

        if let Some(parent) = out_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(&out_path, &raw)?;
        #[cfg(unix)]
        {
            let unix_mode = (external_attrs >> 16) & 0o777;
            if unix_mode != 0 {
                use std::os::unix::fs::PermissionsExt;
                let _ =
                    std::fs::set_permissions(&out_path, std::fs::Permissions::from_mode(unix_mode));
            }
        }
        #[cfg(not(unix))]
        let _ = external_attrs;
    }

    let payload_dir = dest_dir.join("Payload");
    if !payload_dir.is_dir() {
        return Err(ProtocolError::InvalidArgument(
            "IPA archive missing Payload/ directory".to_owned(),
        ));
    }
    for entry in std::fs::read_dir(&payload_dir)? {
        let p = entry?.path();
        if p.is_dir()
            && p.file_name()
                .and_then(|s| s.to_str())
                .is_some_and(|n| n.ends_with(".app"))
        {
            return Ok(p);
        }
    }
    Err(ProtocolError::InvalidArgument(
        "IPA Payload/ directory contains no .app bundle".to_owned(),
    ))
}

/// Options controlling `.ipa` resiging via [`resign_ipa_with_identity`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SignIpaOptions {
    /// Strip `com.apple.networkextension.packet-tunnel` `.appex` plug-ins (unsupported on free
    /// Apple Developer accounts). Defaults to `true`.
    pub strip_packet_tunnel_plugins: bool,
    /// Optional explicit main bundle ID override (defaults to `<orig_bundle_id>.<team_id>`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id_override: Option<String>,
}

impl Default for SignIpaOptions {
    fn default() -> Self {
        Self {
            strip_packet_tunnel_plugins: true,
            bundle_id_override: None,
        }
    }
}

/// Result of signing a full `.ipa` package with [`resign_ipa_with_identity`].
#[derive(Debug, Clone)]
pub struct SignedIpaReport {
    pub ipa_bytes: Vec<u8>,
    pub original_bundle_id: String,
    pub signed_bundle_id: String,
    pub team_id: String,
    pub stripped_plugins: Vec<String>,
    pub signed_binaries: Vec<String>,
}

/// Pure-Rust zero-Xcode `.ipa` resigner:
/// 1. Unpacks `.ipa` to a clean temporary staging directory.
/// 2. Optionally strips `com.apple.networkextension.packet-tunnel` `.appex` plug-ins.
/// 3. Rewrites `CFBundleIdentifier` (`<orig>.<team_id>`) in main `.app` and nested `.xctest` / `.appex`.
/// 4. Writes `embedded.mobileprovision` and merges profile `Entitlements`.
/// 5. Signs all `.dylib`, `.framework`, `.xctest`, `.appex`, and main `.app` binaries in
///    inner-to-outer order with `_CodeSignature/CodeResources` + `LC_CODE_SIGNATURE` (`CS_SuperBlob`).
/// 6. Repacks into a valid signed `.ipa` ready for `InstallationProxyRsdOrUsb`.
pub fn resign_ipa_with_identity(
    ipa_bytes: &[u8],
    identity: &SigningIdentity,
    mobileprovision_bytes: &[u8],
    options: &SignIpaOptions,
) -> ProtocolResult<SignedIpaReport> {
    let profile = parse_mobileprovision_plist(mobileprovision_bytes)?;
    let team_id = if !identity.team_id.trim().is_empty() {
        identity.team_id.trim().to_owned()
    } else if let Some(first) = profile.team_identifier.first() {
        first.clone()
    } else {
        return Err(ProtocolError::InvalidArgument(
            "SigningIdentity.team_id and mobileprovision TeamIdentifier are both empty".to_owned(),
        ));
    };

    let staging_root = std::env::temp_dir().join(format!(
        "agent-iphone-resign-{}-{}",
        std::process::id(),
        Uuid::new_v4().simple()
    ));
    std::fs::create_dir_all(&staging_root)?;
    let result = resign_ipa_in_dir(
        &staging_root,
        ipa_bytes,
        identity,
        &team_id,
        mobileprovision_bytes,
        &profile,
        options,
    );
    let _ = std::fs::remove_dir_all(&staging_root);
    result
}

fn resign_ipa_in_dir(
    staging_root: &Path,
    ipa_bytes: &[u8],
    identity: &SigningIdentity,
    team_id: &str,
    mobileprovision_bytes: &[u8],
    profile: &ProvisioningProfileInfo,
    options: &SignIpaOptions,
) -> ProtocolResult<SignedIpaReport> {
    let app_dir = unpack_ipa_bytes_to_dir(ipa_bytes, staging_root)?;
    let mut stripped_plugins = Vec::new();

    // Step 1: Strip unsupported packet-tunnel .appex plug-ins if requested.
    if options.strip_packet_tunnel_plugins {
        let plugins_dir = app_dir.join("PlugIns");
        if plugins_dir.is_dir() {
            let mut entries: Vec<std::fs::DirEntry> =
                std::fs::read_dir(&plugins_dir)?.collect::<Result<Vec<_>, _>>()?;
            entries.sort_by_key(|e| e.file_name());
            for entry in entries {
                let p = entry.path();
                if p.is_dir()
                    && p.extension().and_then(|s| s.to_str()) == Some("appex")
                    && is_packet_tunnel_appex(&p)
                {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("unknown.appex")
                        .to_owned();
                    std::fs::remove_dir_all(&p)?;
                    stripped_plugins.push(name);
                }
            }
        }
    }

    // Step 2: Read & rewrite main Info.plist CFBundleIdentifier.
    let main_info_path = app_dir.join("Info.plist");
    let (original_bundle_id, signed_bundle_id, main_exec_name) = rewrite_bundle_info_plist(
        &main_info_path,
        team_id,
        options.bundle_id_override.as_deref(),
    )?;

    // Step 3: Write embedded.mobileprovision into main .app bundle.
    std::fs::write(
        app_dir.join("embedded.mobileprovision"),
        mobileprovision_bytes,
    )?;

    // Prepare merged entitlements with updated application-identifier.
    let mut merged_entitlements = profile.entitlements.clone();
    let app_id_prefix = profile
        .application_identifier_prefix
        .first()
        .cloned()
        .unwrap_or_else(|| team_id.to_owned());
    merged_entitlements.insert(
        "application-identifier".into(),
        plist::Value::String(format!("{app_id_prefix}.{signed_bundle_id}")),
    );
    merged_entitlements.insert(
        "com.apple.developer.team-identifier".into(),
        plist::Value::String(team_id.to_owned()),
    );

    let signer = MachOSigner::new(SigningIdentity {
        private_key: identity.private_key.clone(),
        certificate_der: identity.certificate_der.clone(),
        intermediate_certs_der: identity.intermediate_certs_der.clone(),
        team_id: team_id.to_owned(),
    });

    let mut signed_binaries = Vec::new();
    let mut already_signed: BTreeSet<PathBuf> = BTreeSet::new();

    // Step 4: Sign inner-to-outer:
    // 4a. Standalone .dylib files anywhere inside the app bundle.
    let mut dylibs = Vec::new();
    collect_matching_paths(
        &app_dir,
        &|p| p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("dylib"),
        &mut dylibs,
    )?;
    dylibs.sort();
    for dylib in dylibs {
        let raw = std::fs::read(&dylib)?;
        if is_macho_bytes(&raw) {
            let ident = dylib
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("dylib")
                .to_owned();
            let signed = signer.sign_macho_bytes(
                &raw,
                &MachOSignOptions {
                    identifier: ident,
                    info_plist_bytes: None,
                    code_resources_bytes: None,
                    entitlements: None,
                    is_main_executable: false,
                },
            )?;
            std::fs::write(&dylib, signed)?;
            already_signed.insert(dylib.clone());
            signed_binaries.push(rel_string(&app_dir, &dylib));
        }
    }

    // 4b. Nested .framework, .xctest, .appex bundles sorted deepest-first.
    let mut nested_bundles = Vec::new();
    collect_matching_paths(
        &app_dir,
        &|p| {
            p.is_dir()
                && matches!(
                    p.extension().and_then(|s| s.to_str()),
                    Some("framework" | "xctest" | "appex")
                )
        },
        &mut nested_bundles,
    )?;
    // Deepest path first so frameworks inside PlugIns/*.xctest are signed before the .xctest itself.
    nested_bundles.sort_by(|a, b| {
        b.components()
            .count()
            .cmp(&a.components().count())
            .then_with(|| a.cmp(b))
    });

    for bundle in nested_bundles {
        let ext = bundle
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        let info_path = bundle.join("Info.plist");
        let (bundle_id, exec_name) = if info_path.is_file() {
            if ext == "xctest" || ext == "appex" {
                let (_, new_id, exec) = rewrite_bundle_info_plist(&info_path, team_id, None)?;
                (new_id, exec)
            } else {
                let bytes = std::fs::read(&info_path)?;
                let val: plist::Value = plist::from_bytes(&bytes)?;
                let dict = val.as_dictionary().ok_or_else(|| {
                    ProtocolError::InvalidArgument(format!(
                        "nested Info.plist is not a dictionary: {}",
                        info_path.display()
                    ))
                })?;
                let bid = dict
                    .get("CFBundleIdentifier")
                    .and_then(plist::Value::as_string)
                    .unwrap_or("com.agent-iphone.framework")
                    .to_owned();
                let exec = dict
                    .get("CFBundleExecutable")
                    .and_then(plist::Value::as_string)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| {
                        bundle
                            .file_stem()
                            .and_then(|s| s.to_str())
                            .unwrap_or("binary")
                            .to_owned()
                    });
                (bid, exec)
            }
        } else {
            let stem = bundle
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("nested")
                .to_owned();
            (stem.clone(), stem)
        };

        if ext == "appex" {
            std::fs::write(
                bundle.join("embedded.mobileprovision"),
                mobileprovision_bytes,
            )?;
        }

        let exec_path = resolve_confined_bundle_executable(&bundle, &exec_name)?;
        if exec_path.is_file() && !already_signed.contains(&exec_path) {
            let raw = std::fs::read(&exec_path)?;
            if is_macho_bytes(&raw) {
                let code_res = generate_code_resources_plist(&bundle, &exec_name)?;
                let cs_dir = bundle.join("_CodeSignature");
                std::fs::create_dir_all(&cs_dir)?;
                std::fs::write(cs_dir.join("CodeResources"), &code_res)?;

                let info_bytes = info_path
                    .is_file()
                    .then(|| std::fs::read(&info_path))
                    .transpose()?;
                let nested_ent = if ext == "appex" {
                    let mut ent = merged_entitlements.clone();
                    ent.insert(
                        "application-identifier".into(),
                        plist::Value::String(format!("{app_id_prefix}.{bundle_id}")),
                    );
                    Some(ent)
                } else {
                    None
                };

                let signed = signer.sign_macho_bytes(
                    &raw,
                    &MachOSignOptions {
                        identifier: bundle_id,
                        info_plist_bytes: info_bytes,
                        code_resources_bytes: Some(code_res),
                        entitlements: nested_ent,
                        is_main_executable: false,
                    },
                )?;
                std::fs::write(&exec_path, signed)?;
                already_signed.insert(exec_path.clone());
                signed_binaries.push(rel_string(&app_dir, &exec_path));
            }
        }
    }

    // Step 5: Generate main `.app/_CodeSignature/CodeResources` & sign main executable last.
    let main_code_resources = generate_code_resources_plist(&app_dir, &main_exec_name)?;
    let main_cs_dir = app_dir.join("_CodeSignature");
    std::fs::create_dir_all(&main_cs_dir)?;
    std::fs::write(main_cs_dir.join("CodeResources"), &main_code_resources)?;

    let main_exec_path = resolve_confined_bundle_executable(&app_dir, &main_exec_name)?;
    let main_raw = std::fs::read(&main_exec_path).map_err(|e| {
        ProtocolError::InvalidArgument(format!(
            "cannot read main app executable '{}': {e}",
            main_exec_path.display()
        ))
    })?;
    let main_info_bytes = std::fs::read(&main_info_path)?;
    let signed_main = signer.sign_macho_bytes(
        &main_raw,
        &MachOSignOptions {
            identifier: signed_bundle_id.clone(),
            info_plist_bytes: Some(main_info_bytes),
            code_resources_bytes: Some(main_code_resources),
            entitlements: Some(merged_entitlements),
            is_main_executable: true,
        },
    )?;
    std::fs::write(&main_exec_path, signed_main)?;
    signed_binaries.push(rel_string(&app_dir, &main_exec_path));

    // Step 6: Repack signed `.app` directory into `.ipa` ZIP bytes.
    let signed_ipa_bytes = pack_app_dir_to_ipa_bytes(&app_dir)?;
    Ok(SignedIpaReport {
        ipa_bytes: signed_ipa_bytes,
        original_bundle_id,
        signed_bundle_id,
        team_id: team_id.to_owned(),
        stripped_plugins,
        signed_binaries,
    })
}

/// Validate that a `CFBundleExecutable` value is a single safe filename (no `/`, `\`, `..`,
/// NUL, or symlink escape) strictly confined inside `bundle_dir` (`B5`).
pub fn resolve_confined_bundle_executable(
    bundle_dir: &Path,
    exec_name: &str,
) -> ProtocolResult<PathBuf> {
    let trimmed = exec_name.trim();
    if trimmed.is_empty()
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || trimmed.contains('\0')
        || trimmed == "."
        || trimmed == ".."
    {
        return Err(ProtocolError::InvalidArgument(format!(
            "unsafe CFBundleExecutable {exec_name:?}: must be a single filename without path separators or traversal"
        )));
    }
    let mut comps = Path::new(trimmed).components();
    match (comps.next(), comps.next()) {
        (Some(Component::Normal(_)), None) => {}
        _ => {
            return Err(ProtocolError::InvalidArgument(format!(
                "unsafe CFBundleExecutable {exec_name:?}: must be a single normal path component"
            )));
        }
    }
    let candidate = bundle_dir.join(trimmed);
    if let Ok(meta) = std::fs::symlink_metadata(&candidate)
        && meta.file_type().is_symlink()
    {
        return Err(ProtocolError::InvalidArgument(format!(
            "refusing to sign symlinked executable '{}'",
            candidate.display()
        )));
    }
    let canonical_bundle = std::fs::canonicalize(bundle_dir)?;
    if candidate.exists() {
        let canonical_exec = std::fs::canonicalize(&candidate)?;
        if !canonical_exec.starts_with(&canonical_bundle) {
            return Err(ProtocolError::InvalidArgument(format!(
                "CFBundleExecutable {exec_name:?} escapes bundle directory '{}'",
                bundle_dir.display()
            )));
        }
    }
    Ok(candidate)
}

fn is_packet_tunnel_appex(appex_dir: &Path) -> bool {
    let info_path = appex_dir.join("Info.plist");
    let Ok(bytes) = std::fs::read(&info_path) else {
        return false;
    };
    let Ok(val) = plist::from_bytes::<plist::Value>(&bytes) else {
        return false;
    };
    val.as_dictionary()
        .and_then(|d| d.get("NSExtension"))
        .and_then(plist::Value::as_dictionary)
        .and_then(|ext| ext.get("NSExtensionPointIdentifier"))
        .and_then(plist::Value::as_string)
        .is_some_and(|id| id == PACKET_TUNNEL_EXTENSION_POINT)
}

fn rewrite_bundle_info_plist(
    info_path: &Path,
    team_id: &str,
    override_id: Option<&str>,
) -> ProtocolResult<(String, String, String)> {
    let raw = std::fs::read(info_path)?;
    let val: plist::Value = plist::from_bytes(&raw)?;
    let mut dict = val.into_dictionary().ok_or_else(|| {
        ProtocolError::InvalidArgument(format!(
            "Info.plist root must be a dictionary: {}",
            info_path.display()
        ))
    })?;
    let orig_id = dict
        .get("CFBundleIdentifier")
        .and_then(plist::Value::as_string)
        .ok_or_else(|| {
            ProtocolError::InvalidArgument(format!(
                "Info.plist missing CFBundleIdentifier: {}",
                info_path.display()
            ))
        })?
        .to_owned();
    let exec_name = dict
        .get("CFBundleExecutable")
        .and_then(plist::Value::as_string)
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            info_path
                .parent()
                .and_then(|p| p.file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("App")
                .to_owned()
        });

    let suffix = format!(".{team_id}");
    let new_id = if let Some(ov) = override_id {
        ov.to_owned()
    } else if orig_id.ends_with(&suffix) {
        orig_id.clone()
    } else {
        format!("{orig_id}.{team_id}")
    };

    dict.insert(
        "CFBundleIdentifier".into(),
        plist::Value::String(new_id.clone()),
    );

    let mut xml = Vec::new();
    plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(dict))?;
    std::fs::write(info_path, xml)?;
    Ok((orig_id, new_id, exec_name))
}

fn collect_matching_paths(
    dir: &Path,
    pred: &dyn Fn(&Path) -> bool,
    out: &mut Vec<PathBuf>,
) -> ProtocolResult<()> {
    let mut entries: Vec<std::fs::DirEntry> =
        std::fs::read_dir(dir)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let p = entry.path();
        if pred(&p) {
            out.push(p.clone());
        }
        if p.is_dir() {
            collect_matching_paths(&p, pred, out)?;
        }
    }
    Ok(())
}

fn rel_string(root: &Path, path: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

fn is_macho_bytes(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    let le = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let be = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    le == MH_MAGIC_64 || be == FAT_MAGIC || le == FAT_CIGAM
}

fn segname_str(raw: &[u8]) -> &str {
    let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
    std::str::from_utf8(&raw[..end]).unwrap_or_default()
}

fn read_cstr(data: &[u8], offset: usize) -> ProtocolResult<String> {
    let tail = data
        .get(offset..)
        .ok_or_else(|| ProtocolError::InvalidArgument("cstr offset out of bounds".to_owned()))?;
    let end = tail.iter().position(|&b| b == 0).ok_or_else(|| {
        ProtocolError::InvalidArgument("unterminated cstr in CodeDirectory".to_owned())
    })?;
    Ok(String::from_utf8_lossy(&tail[..end]).into_owned())
}

fn align_up(v: usize, align: usize) -> usize {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

fn align_up_u64(v: u64, align: u64) -> u64 {
    if align <= 1 {
        return v;
    }
    (v + align - 1) & !(align - 1)
}

fn read_u16_le(bytes: &[u8], off: usize) -> ProtocolResult<u16> {
    let s = bytes
        .get(off..off + 2)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated u16 LE".to_owned()))?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> ProtocolResult<u32> {
    let s = bytes
        .get(off..off + 4)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated u32 LE".to_owned()))?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u32_be(bytes: &[u8], off: usize) -> ProtocolResult<u32> {
    let s = bytes
        .get(off..off + 4)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated u32 BE".to_owned()))?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_u64_le(bytes: &[u8], off: usize) -> ProtocolResult<u64> {
    let s = bytes
        .get(off..off + 8)
        .ok_or_else(|| ProtocolError::InvalidArgument("truncated u64 LE".to_owned()))?;
    Ok(u64::from_le_bytes([
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
    ]))
}

fn write_u32_le(bytes: &mut [u8], off: usize, val: u32) {
    bytes[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn write_u64_le(bytes: &mut [u8], off: usize, val: u64) {
    bytes[off..off + 8].copy_from_slice(&val.to_le_bytes());
}

/// Build a synthetic valid ARM64 64-bit Mach-O binary (`__TEXT` + `__LINKEDIT` + code payload)
/// for deterministic unit & integration testing.
pub fn build_synthetic_arm64_macho64(filetype: u32, code_payload: &[u8]) -> Vec<u8> {
    // Page 0 (0..4096): mach_header_64 (32B) + __TEXT LC_SEGMENT_64 (72B) + __LINKEDIT LC_SEGMENT_64 (72B)
    //                   + plenty of header padding before section data at 0x1000.
    // Page 1 (4096..):  code_payload padded to 4096 bytes, followed by 64-byte __LINKEDIT area.
    let text_section_off = 0x1000usize;
    let payload_padded = align_up(code_payload.len().max(64), 0x1000);
    let linkedit_off = text_section_off + payload_padded;
    let linkedit_init_size = 64usize;
    let total_size = linkedit_off + linkedit_init_size;

    let mut out = vec![0u8; total_size];
    // mach_header_64
    write_u32_le(&mut out, 0, MH_MAGIC_64);
    write_u32_le(&mut out, 4, 0x0100_000c); // CPU_TYPE_ARM64
    write_u32_le(&mut out, 8, 0); // CPU_SUBTYPE_ARM64_ALL
    write_u32_le(&mut out, 12, filetype);
    write_u32_le(&mut out, 16, 2); // ncmds (__TEXT, __LINKEDIT)
    let text_cmd_size = 72u32 + 80u32; // segment + 1 section (__text)
    let linkedit_cmd_size = 72u32;
    write_u32_le(&mut out, 20, text_cmd_size + linkedit_cmd_size);
    write_u32_le(&mut out, 24, 0x0020_0085); // flags

    // LC_SEGMENT_64 __TEXT at offset 32
    let t_off = 32;
    write_u32_le(&mut out, t_off, LC_SEGMENT_64);
    write_u32_le(&mut out, t_off + 4, text_cmd_size);
    out[t_off + 8..t_off + 14].copy_from_slice(b"__TEXT");
    write_u64_le(&mut out, t_off + 24, 0x1_0000_0000); // vmaddr
    write_u64_le(&mut out, t_off + 32, linkedit_off as u64); // vmsize
    write_u64_le(&mut out, t_off + 40, 0); // fileoff
    write_u64_le(&mut out, t_off + 48, linkedit_off as u64); // filesize
    write_u32_le(&mut out, t_off + 56, 5); // maxprot (R|X)
    write_u32_le(&mut out, t_off + 60, 5); // initprot (R|X)
    write_u32_le(&mut out, t_off + 64, 1); // nsects

    // section_64 __text at t_off + 72
    let s_off = t_off + 72;
    out[s_off..s_off + 6].copy_from_slice(b"__text");
    out[s_off + 16..s_off + 22].copy_from_slice(b"__TEXT");
    write_u64_le(
        &mut out,
        s_off + 32,
        0x1_0000_0000 + text_section_off as u64,
    );
    write_u64_le(&mut out, s_off + 40, code_payload.len() as u64);
    write_u32_le(&mut out, s_off + 48, text_section_off as u32);
    write_u32_le(&mut out, s_off + 52, 2); // align 2^2

    // LC_SEGMENT_64 __LINKEDIT
    let l_off = t_off + text_cmd_size as usize;
    write_u32_le(&mut out, l_off, LC_SEGMENT_64);
    write_u32_le(&mut out, l_off + 4, linkedit_cmd_size);
    out[l_off + 8..l_off + 18].copy_from_slice(b"__LINKEDIT");
    write_u64_le(&mut out, l_off + 24, 0x1_0000_0000 + linkedit_off as u64);
    write_u64_le(&mut out, l_off + 32, 0x1000);
    write_u64_le(&mut out, l_off + 40, linkedit_off as u64);
    write_u64_le(&mut out, l_off + 48, linkedit_init_size as u64);
    write_u32_le(&mut out, l_off + 56, 1); // R
    write_u32_le(&mut out, l_off + 60, 1); // R

    out[text_section_off..text_section_off + code_payload.len()].copy_from_slice(code_payload);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::OnceLock;

    fn test_identity() -> &'static SigningIdentity {
        static ID: OnceLock<SigningIdentity> = OnceLock::new();
        ID.get_or_init(|| {
            let key = generate_rsa2048_keypair().unwrap();
            let cert_der =
                generate_self_signed_dev_cert_der(&key, "Apple Development: Test", "TEAM99999X")
                    .unwrap();
            SigningIdentity {
                private_key: key,
                certificate_der: cert_der,
                intermediate_certs_der: Vec::new(),
                team_id: "TEAM99999X".to_owned(),
            }
        })
    }

    fn make_mock_mobileprovision(team_id: &str, bundle_id: &str, cert_der: &[u8]) -> Vec<u8> {
        let mut ent = plist::Dictionary::new();
        ent.insert(
            "application-identifier".into(),
            plist::Value::String(format!("{team_id}.{bundle_id}")),
        );
        ent.insert(
            "com.apple.developer.team-identifier".into(),
            plist::Value::String(team_id.to_owned()),
        );
        ent.insert("get-task-allow".into(), plist::Value::Boolean(true));
        ent.insert(
            "aps-environment".into(),
            plist::Value::String("development".into()),
        );
        ent.insert(
            "keychain-access-groups".into(),
            plist::Value::Array(vec![plist::Value::String(format!("{team_id}.*"))]),
        );

        let mut root = plist::Dictionary::new();
        root.insert(
            "UUID".into(),
            plist::Value::String("11111111-2222-3333-4444-555555555555".into()),
        );
        root.insert(
            "Name".into(),
            plist::Value::String("iOS Team Provisioning Profile: WDA".into()),
        );
        root.insert(
            "TeamIdentifier".into(),
            plist::Value::Array(vec![plist::Value::String(team_id.to_owned())]),
        );
        root.insert(
            "ApplicationIdentifierPrefix".into(),
            plist::Value::Array(vec![plist::Value::String(team_id.to_owned())]),
        );
        root.insert(
            "ProvisionedDevices".into(),
            plist::Value::Array(vec![plist::Value::String("00008140-TESTUDID".into())]),
        );
        root.insert(
            "DeveloperCertificates".into(),
            plist::Value::Array(vec![plist::Value::Data(cert_der.to_vec())]),
        );
        root.insert("Entitlements".into(), plist::Value::Dictionary(ent));

        let mut xml = Vec::new();
        plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(root)).unwrap();

        // Wrap inside synthetic CMS envelope bytes to verify extraction from binary CMS wrapper.
        let mut cms = Vec::new();
        cms.extend_from_slice(&[0x30, 0x82, 0x01, 0x00, 0x06, 0x09, 0x2a, 0x86]);
        cms.extend_from_slice(&xml);
        cms.extend_from_slice(&[0x31, 0x00, 0x00]);
        cms
    }

    #[test]
    fn signs_verifies_and_detects_tampering_on_arm64_and_universal_macho() {
        let id = test_identity();
        let signer = MachOSigner::new(id.clone());

        let mut ent = plist::Dictionary::new();
        ent.insert("get-task-allow".into(), plist::Value::Boolean(true));
        ent.insert(
            "com.apple.security.count".into(),
            plist::Value::Integer(42.into()),
        );
        ent.insert(
            "application-identifier".into(),
            plist::Value::String("TEAM99999X.com.example.wda".into()),
        );
        ent.insert(
            "keychain-access-groups".into(),
            plist::Value::Array(vec![plist::Value::String("TEAM99999X.*".into())]),
        );
        let mut nested = plist::Dictionary::new();
        nested.insert("flag".into(), plist::Value::Boolean(false));
        ent.insert("nested".into(), plist::Value::Dictionary(nested));

        // Verify DER entitlements encoding starts with APPLICATION 16 tag `0x70`.
        let der_ent = encode_entitlements_der(&ent).unwrap();
        assert_eq!(der_ent[0], 0x70);
        assert!(der_ent.len() > 40);

        let nop_sled: Vec<u8> = [0x1fu8, 0x20, 0x03, 0xd5].repeat(256);
        let raw_macho = build_synthetic_arm64_macho64(MH_EXECUTE, &nop_sled);
        let opts = MachOSignOptions {
            identifier: "com.example.wda.TEAM99999X".to_owned(),
            info_plist_bytes: Some(b"<plist><dict/></plist>".to_vec()),
            code_resources_bytes: Some(b"<plist><dict/></plist>".to_vec()),
            entitlements: Some(ent),
            is_main_executable: true,
        };

        let signed = signer.sign_macho_bytes(&raw_macho, &opts).unwrap();
        let report = verify_macho_code_signature(&signed).unwrap();
        assert!(!report.is_universal);
        assert_eq!(report.slice_count, 1);
        assert_eq!(report.identifier, "com.example.wda.TEAM99999X");
        assert_eq!(report.team_id.as_deref(), Some("TEAM99999X"));
        assert!(report.code_slots_verified >= 2);
        assert!(report.has_xml_entitlements);
        assert!(report.has_der_entitlements);
        assert!(report.cms.signature_valid);
        assert!(report.cms.has_apple_cdhashes_attr);
        // Self-signed test identity must NOT auto-embed Apple WWDR G3 (`GPT P1 #7`).
        assert_eq!(report.cms.certificate_count, 1);
        assert!(!report.cms.has_wwdr_g3_intermediate);
        assert!(report.special_slots_present.contains(&-1));
        assert!(report.special_slots_present.contains(&-2));
        assert!(report.special_slots_present.contains(&-3));
        assert!(report.special_slots_present.contains(&-5));
        assert!(report.special_slots_present.contains(&-7));

        // 1-byte code page tampering MUST be caught!
        let mut tampered = signed.clone();
        tampered[0x1004] ^= 0x01;
        let err = verify_macho_code_signature(&tampered).unwrap_err();
        assert!(
            err.to_string().contains("SHA-256 mismatch"),
            "expected code page mismatch, got: {err}"
        );

        // Universal FAT Mach-O round-trip with 2 slices
        let slice_a = build_synthetic_arm64_macho64(MH_EXECUTE, &[0xaa; 128]);
        let slice_b = build_synthetic_arm64_macho64(MH_EXECUTE, &[0xbb; 128]);
        let off_a = 0x4000usize;
        let off_b = align_up(off_a + slice_a.len(), 0x4000);
        let mut fat = vec![0u8; off_b + slice_b.len()];
        fat[0..4].copy_from_slice(&FAT_MAGIC.to_be_bytes());
        fat[4..8].copy_from_slice(&2u32.to_be_bytes());
        // arch 0
        fat[8..12].copy_from_slice(&0x0100_000cu32.to_be_bytes());
        fat[16..20].copy_from_slice(&(off_a as u32).to_be_bytes());
        fat[20..24].copy_from_slice(&(slice_a.len() as u32).to_be_bytes());
        fat[24..28].copy_from_slice(&14u32.to_be_bytes());
        // arch 1
        fat[28..32].copy_from_slice(&0x0100_0007u32.to_be_bytes());
        fat[36..40].copy_from_slice(&(off_b as u32).to_be_bytes());
        fat[40..44].copy_from_slice(&(slice_b.len() as u32).to_be_bytes());
        fat[44..48].copy_from_slice(&14u32.to_be_bytes());
        fat[off_a..off_a + slice_a.len()].copy_from_slice(&slice_a);
        fat[off_b..off_b + slice_b.len()].copy_from_slice(&slice_b);

        let signed_fat = signer.sign_macho_bytes(&fat, &opts).unwrap();
        let fat_report = verify_macho_code_signature(&signed_fat).unwrap();
        assert!(fat_report.is_universal);
        assert_eq!(fat_report.slice_count, 2);
        assert!(fat_report.cms.signature_valid);
    }

    #[test]
    fn parses_mobileprovision_and_resigns_full_wda_ipa_inner_to_outer() {
        let id = test_identity();
        let mp_bytes = make_mock_mobileprovision(
            &id.team_id,
            "com.facebook.WebDriverAgentRunner.xctrunner.TEAM99999X",
            &id.certificate_der,
        );
        let parsed_mp = parse_mobileprovision_plist(&mp_bytes).unwrap();
        assert_eq!(parsed_mp.uuid, "11111111-2222-3333-4444-555555555555");
        assert_eq!(parsed_mp.team_identifier, vec!["TEAM99999X"]);
        assert_eq!(parsed_mp.provisioned_devices, vec!["00008140-TESTUDID"]);
        assert_eq!(parsed_mp.developer_certificates.len(), 1);
        assert_eq!(
            parsed_mp
                .entitlements
                .get("get-task-allow")
                .and_then(plist::Value::as_boolean),
            Some(true)
        );

        // Build synthetic WebDriverAgentRunner.app with nested .xctest, .dylib, and packet-tunnel .appex
        let tmp = tempfile::tempdir().unwrap();
        let app_dir = tmp.path().join("WebDriverAgentRunner-Runner.app");
        std::fs::create_dir_all(app_dir.join("Frameworks")).unwrap();
        std::fs::create_dir_all(app_dir.join("PlugIns/WebDriverAgentRunner.xctest")).unwrap();
        std::fs::create_dir_all(app_dir.join("PlugIns/PacketTunnel.appex")).unwrap();

        let write_plist = |path: &Path, pairs: &[(&str, plist::Value)]| {
            let mut d = plist::Dictionary::new();
            for (k, v) in pairs {
                d.insert((*k).to_owned(), v.clone());
            }
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(d)).unwrap();
            std::fs::write(path, xml).unwrap();
        };

        write_plist(
            &app_dir.join("Info.plist"),
            &[
                (
                    "CFBundleIdentifier",
                    plist::Value::String("com.facebook.WebDriverAgentRunner.xctrunner".into()),
                ),
                (
                    "CFBundleExecutable",
                    plist::Value::String("WebDriverAgentRunner-Runner".into()),
                ),
            ],
        );
        std::fs::write(
            app_dir.join("WebDriverAgentRunner-Runner"),
            build_synthetic_arm64_macho64(MH_EXECUTE, &[0x11; 128]),
        )
        .unwrap();
        std::fs::write(
            app_dir.join("Frameworks/libWdaHelper.dylib"),
            build_synthetic_arm64_macho64(0x6, &[0x22; 128]),
        )
        .unwrap();
        write_plist(
            &app_dir.join("PlugIns/WebDriverAgentRunner.xctest/Info.plist"),
            &[
                (
                    "CFBundleIdentifier",
                    plist::Value::String("com.facebook.WebDriverAgentRunner".into()),
                ),
                (
                    "CFBundleExecutable",
                    plist::Value::String("WebDriverAgentRunner".into()),
                ),
            ],
        );
        std::fs::write(
            app_dir.join("PlugIns/WebDriverAgentRunner.xctest/WebDriverAgentRunner"),
            build_synthetic_arm64_macho64(0x8, &[0x33; 128]),
        )
        .unwrap();

        let mut ns_ext = plist::Dictionary::new();
        ns_ext.insert(
            "NSExtensionPointIdentifier".into(),
            plist::Value::String(PACKET_TUNNEL_EXTENSION_POINT.into()),
        );
        write_plist(
            &app_dir.join("PlugIns/PacketTunnel.appex/Info.plist"),
            &[
                (
                    "CFBundleIdentifier",
                    plist::Value::String("com.facebook.PacketTunnel".into()),
                ),
                ("NSExtension", plist::Value::Dictionary(ns_ext)),
            ],
        );

        let unsigned_ipa = pack_app_dir_to_ipa_bytes(&app_dir).unwrap();
        let signed_report =
            resign_ipa_with_identity(&unsigned_ipa, id, &mp_bytes, &SignIpaOptions::default())
                .unwrap();

        assert_eq!(
            signed_report.original_bundle_id,
            "com.facebook.WebDriverAgentRunner.xctrunner"
        );
        assert_eq!(
            signed_report.signed_bundle_id,
            "com.facebook.WebDriverAgentRunner.xctrunner.TEAM99999X"
        );
        assert_eq!(signed_report.stripped_plugins, vec!["PacketTunnel.appex"]);
        assert_eq!(signed_report.signed_binaries.len(), 3);
        // Inner-to-outer order: dylib -> xctest -> main executable
        assert!(signed_report.signed_binaries[0].ends_with("libWdaHelper.dylib"));
        assert!(signed_report.signed_binaries[1].ends_with("WebDriverAgentRunner"));
        assert!(signed_report.signed_binaries[2].ends_with("WebDriverAgentRunner-Runner"));

        // Unpack the signed .ipa and cryptographically verify every signed binary + CodeResources!
        let verify_dir = tempfile::tempdir().unwrap();
        let unpacked_app =
            unpack_ipa_bytes_to_dir(&signed_report.ipa_bytes, verify_dir.path()).unwrap();
        assert!(!unpacked_app.join("PlugIns/PacketTunnel.appex").exists());
        assert!(unpacked_app.join("embedded.mobileprovision").is_file());
        assert!(unpacked_app.join("_CodeSignature/CodeResources").is_file());

        let main_rep = verify_macho_code_signature(
            &std::fs::read(unpacked_app.join("WebDriverAgentRunner-Runner")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            main_rep.identifier,
            "com.facebook.WebDriverAgentRunner.xctrunner.TEAM99999X"
        );
        assert!(main_rep.cms.signature_valid);

        let xctest_rep = verify_macho_code_signature(
            &std::fs::read(
                unpacked_app.join("PlugIns/WebDriverAgentRunner.xctest/WebDriverAgentRunner"),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(
            xctest_rep.identifier,
            "com.facebook.WebDriverAgentRunner.TEAM99999X"
        );
        assert!(xctest_rep.cms.signature_valid);

        let dylib_rep = verify_macho_code_signature(
            &std::fs::read(unpacked_app.join("Frameworks/libWdaHelper.dylib")).unwrap(),
        )
        .unwrap();
        assert!(dylib_rep.cms.signature_valid);
    }

    #[test]
    fn b5_confined_bundle_executable_and_pem_identity_and_page_shift_validation() {
        let dir = tempfile::tempdir().unwrap();
        let bundle = dir.path().join("Demo.app");
        std::fs::create_dir_all(&bundle).unwrap();
        std::fs::write(bundle.join("Demo"), b"fake").unwrap();

        // Valid single filename succeeds.
        assert!(resolve_confined_bundle_executable(&bundle, "Demo").is_ok());

        // Traversal / path separator / absolute path MUST fail closed (`B5`).
        for bad in [
            "../outside",
            "../../usr/bin/env",
            "/etc/passwd",
            "sub/Demo",
            "sub\\Demo",
            "",
            ".",
            "..",
        ] {
            assert!(
                resolve_confined_bundle_executable(&bundle, bad).is_err(),
                "expected traversal rejection for {bad:?}"
            );
        }

        // PEM/DER real identity loader verifies key matches certificate.
        let key1 = generate_rsa2048_keypair().unwrap();
        let key2 = generate_rsa2048_keypair().unwrap();
        let cert1 =
            generate_self_signed_dev_cert_der(&key1, "Apple Development: Test", "T1").unwrap();
        use rsa::pkcs8::EncodePrivateKey as _;
        let key1_pem = key1.to_pkcs8_pem(rsa::pkcs8::LineEnding::LF).unwrap();
        let key2_pem = key2.to_pkcs8_pem(rsa::pkcs8::LineEnding::LF).unwrap();

        let loaded =
            SigningIdentity::from_cert_and_key_bytes(&cert1, key1_pem.as_bytes(), "T1").unwrap();
        assert_eq!(loaded.team_id, "T1");
        assert!(
            SigningIdentity::from_cert_and_key_bytes(&cert1, key2_pem.as_bytes(), "T1").is_err(),
            "mismatched private key must be rejected"
        );
    }

    fn issue_test_ca_signed_rsa_cert_der(
        issuer_key: &RsaPrivateKey,
        issuer_cert_der: &[u8],
        subject_key: &RsaPrivateKey,
        common_name: &str,
        org_unit: &str,
    ) -> Vec<u8> {
        let issuer_cert = Certificate::from_der(issuer_cert_der).unwrap();
        let mut leaf_cert = Certificate::from_der(
            &generate_self_signed_dev_cert_der(subject_key, common_name, org_unit).unwrap(),
        )
        .unwrap();
        leaf_cert.tbs_certificate.issuer = issuer_cert.tbs_certificate.subject;
        let tbs_der = leaf_cert.tbs_certificate.to_der().unwrap();
        let signing_key = SigningKey::<Sha256>::new(issuer_key.clone());
        let sig_bytes = signing_key.sign(&tbs_der).to_bytes();
        leaf_cert.signature = BitString::from_bytes(&sig_bytes).unwrap();
        leaf_cert.to_der().unwrap()
    }

    fn build_test_mobileprovision_cms(
        signer_key: &RsaPrivateKey,
        signer_cert_der: &[u8],
        extra_certs_der: &[&[u8]],
        plist_xml: &[u8],
    ) -> Vec<u8> {
        let signer_cert = Certificate::from_der(signer_cert_der).unwrap();
        let digest = sha256_bytes(plist_xml);
        let digest_alg_der = encode_alg_id_der(OID_SHA256).unwrap();
        let sig_alg_der = encode_alg_id_der(OID_RSA_ENCRYPTION).unwrap();

        let attr_ct = encode_cms_attribute(OID_CONTENT_TYPE, &ID_DATA.to_der().unwrap()).unwrap();
        let attr_md =
            encode_cms_attribute(OID_MESSAGE_DIGEST, &der_encode_tlv(0x04, &digest)).unwrap();
        let mut attrs = [attr_ct, attr_md];
        attrs.sort();
        let mut attrs_concat = Vec::new();
        for a in &attrs {
            attrs_concat.extend_from_slice(a);
        }
        let signed_attrs_set = der_encode_tlv(0x31, &attrs_concat);
        let signing_key = SigningKey::<Sha256>::new(signer_key.clone());
        let sig_bytes = signing_key.sign(&signed_attrs_set).to_bytes();

        let mut ias = Vec::new();
        ias.extend_from_slice(&signer_cert.tbs_certificate.issuer.to_der().unwrap());
        ias.extend_from_slice(&signer_cert.tbs_certificate.serial_number.to_der().unwrap());
        let ias_der = der_encode_tlv(0x30, &ias);

        let mut si = Vec::new();
        si.extend_from_slice(&der_encode_signed_int(1));
        si.extend_from_slice(&ias_der);
        si.extend_from_slice(&digest_alg_der);
        si.extend_from_slice(&der_encode_tlv(0xa0, &attrs_concat));
        si.extend_from_slice(&sig_alg_der);
        si.extend_from_slice(&der_encode_tlv(0x04, &sig_bytes));
        let signer_infos = der_encode_tlv(0x31, &der_encode_tlv(0x30, &si));

        let mut eci = Vec::new();
        eci.extend_from_slice(&ID_DATA.to_der().unwrap());
        eci.extend_from_slice(&der_encode_tlv(0xa0, &der_encode_tlv(0x04, plist_xml)));
        let eci_der = der_encode_tlv(0x30, &eci);

        let mut cert_entries: Vec<&[u8]> = vec![signer_cert_der];
        cert_entries.extend_from_slice(extra_certs_der);
        cert_entries.sort_unstable();
        let mut certs_concat = Vec::new();
        for c in cert_entries {
            certs_concat.extend_from_slice(c);
        }

        let mut sd = Vec::new();
        sd.extend_from_slice(&der_encode_signed_int(1));
        sd.extend_from_slice(&der_encode_tlv(0x31, &digest_alg_der));
        sd.extend_from_slice(&eci_der);
        sd.extend_from_slice(&der_encode_tlv(0xa0, &certs_concat));
        sd.extend_from_slice(&signer_infos);
        let sd_der = der_encode_tlv(0x30, &sd);

        let mut ci = Vec::new();
        ci.extend_from_slice(&ID_SIGNED_DATA.to_der().unwrap());
        ci.extend_from_slice(&der_encode_tlv(0xa0, &sd_der));
        der_encode_tlv(0x30, &ci)
    }

    #[test]
    fn gpt_v8_p1_1_cryptographic_apple_signing_materials_verification() {
        let root_key = generate_rsa2048_keypair().unwrap();
        let root_cert =
            generate_self_signed_dev_cert_der(&root_key, "Test Root CA", "ROOT").unwrap();

        let wwdr_key = generate_rsa2048_keypair().unwrap();
        let wwdr_cert = issue_test_ca_signed_rsa_cert_der(
            &root_key,
            &root_cert,
            &wwdr_key,
            "Test WWDR CA",
            "G3",
        );

        let profile_signer_key = generate_rsa2048_keypair().unwrap();
        let profile_signer_cert = issue_test_ca_signed_rsa_cert_der(
            &root_key,
            &root_cert,
            &profile_signer_key,
            "Test Provisioning Profile Signer",
            "PROF",
        );

        let leaf_key = generate_rsa2048_keypair().unwrap();
        let leaf_cert = issue_test_ca_signed_rsa_cert_der(
            &wwdr_key,
            &wwdr_cert,
            &leaf_key,
            "Apple Development: Test Dev",
            "TEAM99999X",
        );

        assert!(verify_x509_cert_signed_by(&leaf_cert, &wwdr_cert));
        let mut tampered_leaf = leaf_cert.clone();
        *tampered_leaf.last_mut().unwrap() ^= 0x01;
        assert!(!verify_x509_cert_signed_by(&tampered_leaf, &wwdr_cert));

        let build_profile_xml = |cert_bytes: &[u8], app_id: &str, exp_iso: &str, all_devs: bool| {
            let mut ent = plist::Dictionary::new();
            ent.insert(
                "application-identifier".into(),
                plist::Value::String(app_id.into()),
            );
            let mut dict = plist::Dictionary::new();
            dict.insert("UUID".into(), plist::Value::String("1111-2222".into()));
            dict.insert("Name".into(), plist::Value::String("WDA Dev".into()));
            dict.insert(
                "TeamIdentifier".into(),
                plist::Value::Array(vec![plist::Value::String("TEAM99999X".into())]),
            );
            dict.insert(
                "ProvisionedDevices".into(),
                plist::Value::Array(vec![plist::Value::String("00008140-TESTUDID".into())]),
            );
            if all_devs {
                dict.insert("ProvisionsAllDevices".into(), plist::Value::Boolean(true));
            }
            dict.insert(
                "ExpirationDate".into(),
                plist::Value::String(exp_iso.into()),
            );
            dict.insert(
                "DeveloperCertificates".into(),
                plist::Value::Array(vec![plist::Value::Data(cert_bytes.to_vec())]),
            );
            dict.insert("Entitlements".into(), plist::Value::Dictionary(ent));
            let mut xml = Vec::new();
            plist::to_writer_xml(&mut xml, &plist::Value::Dictionary(dict)).unwrap();
            xml
        };

        let now = Utc::now();
        let future_exp = (now + chrono::Duration::days(30)).to_rfc3339();
        let past_exp = (now - chrono::Duration::days(1)).to_rfc3339();
        let valid_xml =
            build_profile_xml(&leaf_cert, "TEAM99999X.com.example.*", &future_exp, false);
        let valid_cms = build_test_mobileprovision_cms(
            &profile_signer_key,
            &profile_signer_cert,
            &[],
            &valid_xml,
        );

        // Without explicit trust roots: CA-issued leaf + CA-signed CMS profile verifies structurally
        // and cryptographically, while self-issued leaf certificates are rejected!
        verify_signing_materials_with_trust(
            &leaf_cert,
            &valid_cms,
            Some("com.example.wda"),
            Some("00008140-TESTUDID"),
            &[],
            now,
        )
        .unwrap();
        let self_signed_key = generate_rsa2048_keypair().unwrap();
        let self_signed_cert =
            generate_self_signed_dev_cert_der(&self_signed_key, "Self Signed", "TEAM99999X")
                .unwrap();
        assert!(
            verify_signing_materials_with_trust(
                &self_signed_cert,
                &valid_cms,
                Some("com.example.wda"),
                Some("00008140-TESTUDID"),
                &[],
                now,
            )
            .is_err(),
            "self-issued leaf cert must be rejected without --allow-self-signed"
        );

        // With explicit user-supplied trust roots (`--apple-ca`): valid leaf + signed CMS profile +
        // wildcard bundle ID + UDID passes!
        let trust_bundle = [wwdr_cert.as_slice(), root_cert.as_slice()];
        verify_signing_materials_with_trust(
            &leaf_cert,
            &valid_cms,
            Some("com.example.wda.xctrunner"),
            Some("00008140-TESTUDID"),
            &trust_bundle,
            now,
        )
        .unwrap();

        // CMS builder embeds explicit intermediate CA certificates and verifies cleanly!
        let cms_with_chain = build_cms_signed_data_with_chain(
            &leaf_key,
            &leaf_cert,
            &[wwdr_cert.as_slice()],
            b"synthetic-code-directory-bytes",
        )
        .unwrap();
        let extracted = extract_cms_certificates(&cms_with_chain).unwrap();
        assert_eq!(extracted.len(), 2);
        assert!(extracted.contains(&leaf_cert));
        assert!(extracted.contains(&wwdr_cert));
        assert!(
            verify_cms_signed_data(&cms_with_chain, b"synthetic-code-directory-bytes")
                .unwrap()
                .signature_valid
        );

        // Unsigned raw XML plist MUST be rejected!
        assert!(
            verify_signing_materials_with_trust(
                &leaf_cert,
                &valid_xml,
                Some("com.example.wda"),
                Some("00008140-TESTUDID"),
                &trust_bundle,
                now,
            )
            .is_err()
        );

        // Tampered CMS signature MUST be rejected!
        let mut tampered_cms = valid_cms.clone();
        *tampered_cms.last_mut().unwrap() ^= 0x01;
        assert!(
            verify_signing_materials_with_trust(
                &leaf_cert,
                &tampered_cms,
                Some("com.example.wda"),
                Some("00008140-TESTUDID"),
                &trust_bundle,
                now,
            )
            .is_err()
        );

        // Profile signed by rogue CA MUST be rejected!
        let rogue_key = generate_rsa2048_keypair().unwrap();
        let rogue_cert = generate_self_signed_dev_cert_der(&rogue_key, "Rogue CA", "EVIL").unwrap();
        let rogue_cms = build_test_mobileprovision_cms(&rogue_key, &rogue_cert, &[], &valid_xml);
        assert!(
            verify_signing_materials_with_trust(
                &leaf_cert,
                &rogue_cms,
                Some("com.example.wda"),
                Some("00008140-TESTUDID"),
                &trust_bundle,
                now,
            )
            .is_err()
        );

        // Expired profile MUST be rejected!
        let expired_xml =
            build_profile_xml(&leaf_cert, "TEAM99999X.com.example.*", &past_exp, false);
        let expired_cms = build_test_mobileprovision_cms(
            &profile_signer_key,
            &profile_signer_cert,
            &[],
            &expired_xml,
        );
        assert!(
            verify_signing_materials_with_trust(
                &leaf_cert,
                &expired_cms,
                Some("com.example.wda"),
                Some("00008140-TESTUDID"),
                &trust_bundle,
                now,
            )
            .is_err()
        );

        // Unauthorized bundle ID (including boundary attack `com.exampleevil.app`) MUST be rejected!
        for bad_bid in ["com.other.app", "com.exampleevil.app"] {
            assert!(
                verify_signing_materials_with_trust(
                    &leaf_cert,
                    &valid_cms,
                    Some(bad_bid),
                    Some("00008140-TESTUDID"),
                    &trust_bundle,
                    now,
                )
                .is_err(),
                "bundle ID {bad_bid} should not match TEAM99999X.com.example.*"
            );
        }

        // Unprovisioned UDID MUST be rejected unless `ProvisionsAllDevices: true`!
        assert!(
            verify_signing_materials_with_trust(
                &leaf_cert,
                &valid_cms,
                Some("com.example.wda"),
                Some("00008140-OTHER"),
                &trust_bundle,
                now,
            )
            .is_err()
        );

        let enterprise_xml = build_profile_xml(&leaf_cert, "TEAM99999X.*", &future_exp, true);
        let enterprise_cms = build_test_mobileprovision_cms(
            &profile_signer_key,
            &profile_signer_cert,
            &[],
            &enterprise_xml,
        );
        verify_signing_materials_with_trust(
            &leaf_cert,
            &enterprise_cms,
            Some("com.any.bundle"),
            Some("00008140-OTHER"),
            &trust_bundle,
            now,
        )
        .unwrap();
    }
}
