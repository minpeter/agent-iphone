//! Pure-Rust Wi-Fi HTTP/HTTPS TLS-terminating MITM capture proxy (`Section 2 #1`).
//!
//! Provides full L7 HTTP/1.1 & HTTPS visibility for Wi-Fi iPhones, Simulators, and Android
//! devices without USB `pcapd`, with built-in security guardrails:
//! - Dynamic P-256 ECDSA X.509v3 Root CA & bounded LRU per-host leaf certificate signer,
//! - One-tap iOS `.mobileconfig` (`com.apple.security.root`) and `proxy.pac` setup endpoints
//!   served on `http://agent-iphone.mitm/`,
//! - SSRF & self-loop protection refusing loopback, unspecified, link-local, and multicast
//!   upstreams unless explicitly opted in for local tests,
//! - Never-decrypt raw TCP passthrough for Apple auth (`*.apple.com`, `*.icloud.com`,
//!   `*.mzstatic.com`) and financial/payment domains (`*bank*`, `*pay*`, `*wallet*`, `*card*`,
//!   `*toss*`, `*kakaopay*`, plus custom `bypass_domains`),
//! - Automatic certificate-pinning passthrough (10-minute TTL) whenever a client rejects our
//!   MITM leaf certificate during TLS handshake,
//! - Secret-redacted L7 capture stripping sensitive headers (`Authorization`, `Cookie`,
//!   `Set-Cookie`, `Proxy-Authorization`, `X-Api-Key`), redacting query strings, and scrubbing
//!   Bearer/JWT/password/OTP values from bounded `<= 2048`-byte UTF-8 body previews.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use aws_lc_rs::rand::{SecureRandom, SystemRandom};
use aws_lc_rs::signature::{ECDSA_P256_SHA256_ASN1_SIGNING, EcdsaKeyPair, KeyPair};
use const_oid::ObjectIdentifier;
use const_oid::db::rfc5912::{
    ECDSA_WITH_SHA_256, ID_EC_PUBLIC_KEY, ID_KP_SERVER_AUTH, SECP_256_R_1,
};
use der::asn1::{
    BitString, GeneralizedTime, Ia5String, OctetString, SetOfVec, UtcTime, Utf8StringRef,
};
use der::{Any, DateTime, Decode, Encode};
use pem_rfc7468::LineEnding;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer, ServerName};
use sha2::{Digest, Sha256};
use spki::{AlgorithmIdentifierOwned, SubjectPublicKeyInfoOwned};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;
use tokio_rustls::{TlsAcceptor, TlsConnector};
use tracing::debug;
use uuid::Uuid;
use x509_cert::attr::AttributeTypeAndValue;
use x509_cert::certificate::{Certificate, TbsCertificate, Version};
use x509_cert::ext::AsExtension;
use x509_cert::ext::pkix::name::GeneralName;
use x509_cert::ext::pkix::{
    AuthorityKeyIdentifier, BasicConstraints, ExtendedKeyUsage, KeyUsage, KeyUsages,
    SubjectAltName, SubjectKeyIdentifier,
};
use x509_cert::name::{Name, RdnSequence, RelativeDistinguishedName};
use x509_cert::serial_number::SerialNumber;
use x509_cert::time::{Time, Validity};
use zeroize::Zeroizing;

use serde::{Deserialize, Serialize};

use crate::error::{ProtocolError, ProtocolResult};
use crate::traffic::{
    TrafficCaptureReport, redact_sensitive_url_query, report_from_mitm_exchanges,
};

/// Virtual setup host served directly by [`MitmTrafficProxy`] for one-tap CA installation.
pub const MITM_SETUP_HOST: &str = "agent-iphone.mitm";

/// Default LRU capacity for dynamically signed per-hostname leaf TLS server configs.
pub const DEFAULT_LEAF_CACHE_CAPACITY: usize = 256;

/// Default upper bound on retained [`MitmHttpExchange`] entries in memory.
pub const DEFAULT_MAX_MITM_EXCHANGES: usize = 2_048;

/// Maximum UTF-8 byte length stored in [`MitmHttpExchange::request_body_preview`] and
/// [`MitmHttpExchange::response_body_preview`].
pub const MAX_MITM_BODY_PREVIEW_BYTES: usize = 2_048;

/// Default TTL for hosts automatically learned as TLS certificate-pinned.
pub const DEFAULT_PINNED_PASSTHROUGH_TTL: Duration = Duration::from_secs(600);

const MAX_HTTP_HEAD_BYTES: usize = 64 * 1024;
const RAW_BODY_CAPTURE_LIMIT: usize = 4_096;
const MAX_PARSE_HEADERS: usize = 128;

const OID_COMMON_NAME: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.4.3");
const OID_ORGANIZATION: ObjectIdentifier = ObjectIdentifier::new_unwrap("2.5.4.10");

const APPLE_BYPASS_SUFFIXES: &[&str] = &["apple.com", "icloud.com", "mzstatic.com"];

const FINANCIAL_BYPASS_KEYWORDS: &[&str] = &["bank", "pay", "wallet", "card", "toss", "kakaopay"];

const STRIPPED_HEADERS: &[&str] = &[
    "authorization",
    "cookie",
    "set-cookie",
    "proxy-authorization",
    "x-api-key",
    "x-auth-token",
    "x-csrf-token",
    "x-xsrf-token",
];

const SENSITIVE_BODY_KEYS: &[&str] = &[
    "password",
    "passwd",
    "pwd",
    "secret",
    "access_token",
    "refresh_token",
    "id_token",
    "token",
    "otp",
    "passcode",
    "pin",
    "api_key",
    "apikey",
    "cvv",
    "card_number",
];

struct LeafCertCache {
    capacity: usize,
    order: VecDeque<String>,
    entries: HashMap<String, Arc<rustls::ServerConfig>>,
}

impl LeafCertCache {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            order: VecDeque::new(),
            entries: HashMap::new(),
        }
    }

    fn get(&mut self, host: &str) -> Option<Arc<rustls::ServerConfig>> {
        let cfg = self.entries.get(host).cloned()?;
        if let Some(pos) = self.order.iter().position(|h| h == host) {
            self.order.remove(pos);
        }
        self.order.push_back(host.to_owned());
        Some(cfg)
    }

    fn insert(&mut self, host: String, cfg: Arc<rustls::ServerConfig>) {
        if let Some(pos) = self.order.iter().position(|h| h == &host) {
            self.order.remove(pos);
        } else if self.entries.len() >= self.capacity {
            if let Some(evicted) = self.order.pop_front() {
                self.entries.remove(&evicted);
            }
        }
        self.order.push_back(host.clone());
        self.entries.insert(host, cfg);
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// Dynamic X.509v3 Root CA and LRU-cached per-host leaf certificate signer.
pub struct MitmCertificateAuthority {
    ca_cert_der: Vec<u8>,
    ca_cert_pem: String,
    ca_key_pkcs8_der: Zeroizing<Vec<u8>>,
    ca_keypair: Arc<EcdsaKeyPair>,
    ca_subject: Name,
    ca_ski: [u8; 20],
    leaf_cache: StdMutex<LeafCertCache>,
}

impl std::fmt::Debug for MitmCertificateAuthority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MitmCertificateAuthority")
            .field("fingerprint_sha256", &self.ca_fingerprint_sha256())
            .finish()
    }
}

impl MitmCertificateAuthority {
    /// Generate a fresh ephemeral in-memory P-256 ECDSA X.509v3 Root CA.
    pub fn generate_ephemeral() -> ProtocolResult<Self> {
        let rng = SystemRandom::new();
        let pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
            .map_err(|e| ProtocolError::Connection(format!("MITM CA keygen failed: {e}")))?;
        let key_der = Zeroizing::new(pkcs8.as_ref().to_vec());
        let keypair = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &key_der)
            .map_err(|e| ProtocolError::Connection(format!("MITM CA key parse failed: {e}")))?;

        let ca_subject = build_dn("agent-iphone MITM Root CA", Some("agent-iphone"))?;
        let ca_ski = compute_ski(keypair.public_key().as_ref());

        let now = SystemTime::now();
        let not_before = now
            .checked_sub(Duration::from_secs(24 * 3600))
            .unwrap_or(UNIX_EPOCH);
        let not_after = now + Duration::from_secs(365 * 24 * 3600);

        let spki = build_p256_spki(keypair.public_key().as_ref())?;
        let sig_alg = ecdsa_sha256_alg_id();

        let mut extensions = Vec::new();
        let bc = BasicConstraints {
            ca: true,
            path_len_constraint: Some(0),
        };
        extensions.push(
            bc.to_extension(&ca_subject, &extensions).map_err(|e| {
                ProtocolError::Connection(format!("encode CA BasicConstraints: {e}"))
            })?,
        );
        let ku = KeyUsage(KeyUsages::KeyCertSign | KeyUsages::CRLSign);
        extensions.push(
            ku.to_extension(&ca_subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("encode CA KeyUsage: {e}")))?,
        );
        let ski_ext = SubjectKeyIdentifier(
            OctetString::new(ca_ski.as_slice())
                .map_err(|e| ProtocolError::Connection(format!("encode CA SKI: {e}")))?,
        );
        extensions.push(
            ski_ext
                .to_extension(&ca_subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("encode CA SKI ext: {e}")))?,
        );

        let tbs = TbsCertificate {
            version: Version::V3,
            serial_number: random_serial_number(&rng)?,
            signature: sig_alg.clone(),
            issuer: ca_subject.clone(),
            validity: Validity {
                not_before: system_time_to_x509_time(not_before)?,
                not_after: system_time_to_x509_time(not_after)?,
            },
            subject: ca_subject.clone(),
            subject_public_key_info: spki,
            issuer_unique_id: None,
            subject_unique_id: None,
            extensions: Some(extensions),
        };

        let cert_der = sign_tbs_certificate(tbs, &keypair, &rng)?;
        let cert_pem = pem_rfc7468::encode_string("CERTIFICATE", LineEnding::LF, &cert_der)
            .map_err(|e| ProtocolError::Connection(format!("encode CA PEM: {e}")))?;

        Ok(Self {
            ca_cert_der: cert_der,
            ca_cert_pem: cert_pem,
            ca_key_pkcs8_der: key_der,
            ca_keypair: Arc::new(keypair),
            ca_subject,
            ca_ski,
            leaf_cache: StdMutex::new(LeafCertCache::new(DEFAULT_LEAF_CACHE_CAPACITY)),
        })
    }

    /// Load an existing Root CA from `dir` (`ca_cert.der` + `ca_key.pem`) or generate and
    /// persist `ca_cert.pem`, `ca_cert.der`, and owner-only `0600` `ca_key.pem`.
    pub fn load_or_generate(dir: &Path) -> ProtocolResult<Self> {
        std::fs::create_dir_all(dir)?;
        let cert_der_path = dir.join("ca_cert.der");
        let cert_pem_path = dir.join("ca_cert.pem");
        let key_pem_path = dir.join("ca_key.pem");

        if cert_der_path.exists() && key_pem_path.exists() {
            if let Ok(loaded) = Self::load_from_paths(&cert_der_path, &key_pem_path) {
                return Ok(loaded);
            }
        }

        let ca = Self::generate_ephemeral()?;
        std::fs::write(&cert_der_path, &ca.ca_cert_der)?;
        std::fs::write(&cert_pem_path, ca.ca_cert_pem.as_bytes())?;
        let key_pem = Zeroizing::new(
            pem_rfc7468::encode_string("PRIVATE KEY", LineEnding::LF, &ca.ca_key_pkcs8_der)
                .map_err(|e| ProtocolError::Connection(format!("encode CA key PEM: {e}")))?,
        );
        write_owner_only_sync(&key_pem_path, key_pem.as_bytes())?;
        Ok(ca)
    }

    fn load_from_paths(cert_der_path: &Path, key_pem_path: &Path) -> ProtocolResult<Self> {
        let cert_der = std::fs::read(cert_der_path)?;
        let key_pem = Zeroizing::new(std::fs::read_to_string(key_pem_path)?);
        let (label, key_der_raw) = pem_rfc7468::decode_vec(key_pem.as_bytes())
            .map_err(|e| ProtocolError::Connection(format!("decode CA key PEM: {e}")))?;
        if label != "PRIVATE KEY" {
            return Err(ProtocolError::Connection(format!(
                "unexpected PEM label {label:?} in CA key"
            )));
        }
        let key_der = Zeroizing::new(key_der_raw);
        let keypair = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &key_der)
            .map_err(|e| ProtocolError::Connection(format!("parse CA PKCS#8 key: {e}")))?;
        let cert = Certificate::from_der(&cert_der)
            .map_err(|e| ProtocolError::Connection(format!("parse CA DER cert: {e}")))?;
        let ca_subject = cert.tbs_certificate.subject.clone();
        let ca_ski = compute_ski(keypair.public_key().as_ref());
        let cert_pem = pem_rfc7468::encode_string("CERTIFICATE", LineEnding::LF, &cert_der)
            .map_err(|e| ProtocolError::Connection(format!("encode CA PEM: {e}")))?;

        Ok(Self {
            ca_cert_der: cert_der,
            ca_cert_pem: cert_pem,
            ca_key_pkcs8_der: key_der,
            ca_keypair: Arc::new(keypair),
            ca_subject,
            ca_ski,
            leaf_cache: StdMutex::new(LeafCertCache::new(DEFAULT_LEAF_CACHE_CAPACITY)),
        })
    }

    /// DER-encoded Root CA X.509v3 certificate bytes.
    pub fn ca_cert_der(&self) -> &[u8] {
        &self.ca_cert_der
    }

    /// PEM-encoded Root CA X.509v3 certificate string.
    pub fn ca_cert_pem(&self) -> &str {
        &self.ca_cert_pem
    }

    /// Lowercase colon-separated SHA-256 fingerprint of the Root CA certificate.
    pub fn ca_fingerprint_sha256(&self) -> String {
        let digest = Sha256::digest(&self.ca_cert_der);
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<Vec<_>>()
            .join(":")
    }

    /// Async wrapper around [`Self::server_config_for_host`]: returns immediately on LRU cache
    /// hit and offloads ECDSA P-256 leaf keygen + X.509 signing onto `tokio::task::spawn_blocking`.
    pub async fn server_config_for_host_async(
        self: &Arc<Self>,
        host: String,
    ) -> ProtocolResult<Arc<rustls::ServerConfig>> {
        let normalized = normalize_host(&host)?;
        if let Ok(mut cache) = self.leaf_cache.lock()
            && let Some(hit) = cache.get(&normalized)
        {
            return Ok(hit);
        }
        let ca = Arc::clone(self);
        tokio::task::spawn_blocking(move || ca.server_config_for_host(&normalized))
            .await
            .map_err(|e| {
                ProtocolError::Connection(format!("leaf cert generation task failed: {e}"))
            })?
    }

    /// Issue (or fetch from LRU cache) a TLS [`rustls::ServerConfig`] presenting a leaf
    /// certificate signed by this CA for `host` (DNS hostname or IP literal).
    pub fn server_config_for_host(&self, host: &str) -> ProtocolResult<Arc<rustls::ServerConfig>> {
        let normalized = normalize_host(host)?;
        if let Ok(mut cache) = self.leaf_cache.lock() {
            if let Some(hit) = cache.get(&normalized) {
                return Ok(hit);
            }
        }

        let (leaf_cert_der, leaf_key_pkcs8) = self.issue_leaf_certificate(&normalized)?;

        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let cert_chain = vec![
            CertificateDer::from(leaf_cert_der),
            CertificateDer::from(self.ca_cert_der.clone()),
        ];
        let key_der = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(leaf_key_pkcs8.to_vec()));

        let mut server_cfg = rustls::ServerConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|e| ProtocolError::Connection(format!("rustls ServerConfig versions: {e}")))?
            .with_no_client_auth()
            .with_single_cert(cert_chain, key_der)
            .map_err(|e| ProtocolError::Connection(format!("rustls ServerConfig cert: {e}")))?;
        server_cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
        let arc_cfg = Arc::new(server_cfg);

        if let Ok(mut cache) = self.leaf_cache.lock() {
            cache.insert(normalized, Arc::clone(&arc_cfg));
        }
        Ok(arc_cfg)
    }

    /// Generate a signed X.509v3 server leaf certificate (`DER`) and its PKCS#8 private key (`DER`).
    pub fn issue_leaf_certificate(
        &self,
        host: &str,
    ) -> ProtocolResult<(Vec<u8>, Zeroizing<Vec<u8>>)> {
        let normalized = normalize_host(host)?;
        let rng = SystemRandom::new();
        let leaf_pkcs8 = EcdsaKeyPair::generate_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &rng)
            .map_err(|e| ProtocolError::Connection(format!("leaf keygen failed: {e}")))?;
        let leaf_key_der = Zeroizing::new(leaf_pkcs8.as_ref().to_vec());
        let leaf_kp = EcdsaKeyPair::from_pkcs8(&ECDSA_P256_SHA256_ASN1_SIGNING, &leaf_key_der)
            .map_err(|e| ProtocolError::Connection(format!("leaf key parse failed: {e}")))?;

        let now = SystemTime::now();
        let not_before = now
            .checked_sub(Duration::from_secs(24 * 3600))
            .unwrap_or(UNIX_EPOCH);
        let not_after = now + Duration::from_secs(30 * 24 * 3600);

        let subject = build_dn(&normalized, None)?;
        let spki = build_p256_spki(leaf_kp.public_key().as_ref())?;
        let leaf_ski = compute_ski(leaf_kp.public_key().as_ref());

        let mut extensions = Vec::new();
        let bc = BasicConstraints {
            ca: false,
            path_len_constraint: None,
        };
        extensions.push(
            bc.to_extension(&subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("leaf BasicConstraints: {e}")))?,
        );
        let ku = KeyUsage(KeyUsages::DigitalSignature | KeyUsages::KeyEncipherment);
        extensions.push(
            ku.to_extension(&subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("leaf KeyUsage: {e}")))?,
        );
        let eku = ExtendedKeyUsage(vec![ID_KP_SERVER_AUTH]);
        extensions.push(
            eku.to_extension(&subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("leaf EKU: {e}")))?,
        );

        let san_entry = if let Ok(ip) = normalized.parse::<IpAddr>() {
            GeneralName::from(ip)
        } else {
            let ia5 = Ia5String::new(&normalized).map_err(|e| {
                ProtocolError::InvalidArgument(format!("invalid DNS SAN {normalized:?}: {e}"))
            })?;
            GeneralName::DnsName(ia5)
        };
        let san = SubjectAltName(vec![san_entry]);
        extensions.push(
            san.to_extension(&subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("leaf SAN: {e}")))?,
        );

        let ski_ext = SubjectKeyIdentifier(
            OctetString::new(leaf_ski.as_slice())
                .map_err(|e| ProtocolError::Connection(format!("leaf SKI: {e}")))?,
        );
        extensions.push(
            ski_ext
                .to_extension(&subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("leaf SKI ext: {e}")))?,
        );
        let aki_ext = AuthorityKeyIdentifier {
            key_identifier: Some(
                OctetString::new(self.ca_ski.as_slice())
                    .map_err(|e| ProtocolError::Connection(format!("leaf AKI: {e}")))?,
            ),
            authority_cert_issuer: None,
            authority_cert_serial_number: None,
        };
        extensions.push(
            aki_ext
                .to_extension(&subject, &extensions)
                .map_err(|e| ProtocolError::Connection(format!("leaf AKI ext: {e}")))?,
        );

        let tbs = TbsCertificate {
            version: Version::V3,
            serial_number: random_serial_number(&rng)?,
            signature: ecdsa_sha256_alg_id(),
            issuer: self.ca_subject.clone(),
            validity: Validity {
                not_before: system_time_to_x509_time(not_before)?,
                not_after: system_time_to_x509_time(not_after)?,
            },
            subject,
            subject_public_key_info: spki,
            issuer_unique_id: None,
            subject_unique_id: None,
            extensions: Some(extensions),
        };

        let leaf_der = sign_tbs_certificate(tbs, &self.ca_keypair, &rng)?;
        Ok((leaf_der, leaf_key_der))
    }

    /// Generate an installable iOS Configuration Profile XML plist (`PayloadType =
    /// com.apple.security.root`) so an iPhone user can install the MITM Root CA in one tap.
    pub fn generate_ios_ca_mobileconfig(&self, proxy_host_hint: Option<&str>) -> Vec<u8> {
        let mut root_payload = plist::Dictionary::new();
        root_payload.insert(
            "PayloadCertificateFileName".into(),
            plist::Value::String("agent-iphone-mitm-ca.cer".into()),
        );
        root_payload.insert(
            "PayloadContent".into(),
            plist::Value::Data(self.ca_cert_der.clone()),
        );
        root_payload.insert(
            "PayloadDescription".into(),
            plist::Value::String(
                "Installs the local agent-iphone MITM Root CA for HTTP/HTTPS inspection.".into(),
            ),
        );
        root_payload.insert(
            "PayloadDisplayName".into(),
            plist::Value::String("agent-iphone MITM Root CA".into()),
        );
        root_payload.insert(
            "PayloadIdentifier".into(),
            plist::Value::String("com.agent-iphone.mitm.root-ca".into()),
        );
        root_payload.insert(
            "PayloadType".into(),
            plist::Value::String("com.apple.security.root".into()),
        );
        root_payload.insert(
            "PayloadUUID".into(),
            plist::Value::String(Uuid::new_v4().to_string().to_uppercase()),
        );
        root_payload.insert("PayloadVersion".into(), plist::Value::Integer(1.into()));

        let desc = match proxy_host_hint.map(str::trim).filter(|s| !s.is_empty()) {
            Some(hint) => format!(
                "agent-iphone MITM Root CA (proxy: {hint}). Enable full trust in Settings > General > About > Certificate Trust Settings."
            ),
            None => "agent-iphone MITM Root CA. Enable full trust in Settings > General > About > Certificate Trust Settings.".to_owned(),
        };

        let mut profile = plist::Dictionary::new();
        profile.insert(
            "PayloadContent".into(),
            plist::Value::Array(vec![plist::Value::Dictionary(root_payload)]),
        );
        profile.insert("PayloadDescription".into(), plist::Value::String(desc));
        profile.insert(
            "PayloadDisplayName".into(),
            plist::Value::String("agent-iphone MITM Proxy CA".into()),
        );
        profile.insert(
            "PayloadIdentifier".into(),
            plist::Value::String("com.agent-iphone.mitm.profile".into()),
        );
        profile.insert(
            "PayloadOrganization".into(),
            plist::Value::String("agent-iphone".into()),
        );
        profile.insert(
            "PayloadRemovalDisallowed".into(),
            plist::Value::Boolean(false),
        );
        profile.insert(
            "PayloadType".into(),
            plist::Value::String("Configuration".into()),
        );
        profile.insert(
            "PayloadUUID".into(),
            plist::Value::String(Uuid::new_v4().to_string().to_uppercase()),
        );
        profile.insert("PayloadVersion".into(), plist::Value::Integer(1.into()));

        let mut out = Vec::new();
        let _ = plist::to_writer_xml(&mut out, &plist::Value::Dictionary(profile));
        out
    }

    /// Generate a Proxy Auto-Configuration (`proxy.pac`) script directing traffic to `proxy_host_port`.
    pub fn generate_proxy_pac(&self, proxy_host_port: &str) -> String {
        let safe_target: String = proxy_host_port
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | ':' | '-' | '[' | ']'))
            .collect();
        format!(
            "function FindProxyForURL(url, host) {{\n  if (isPlainHostName(host) || dnsDomainIs(host, \".local\") || shExpMatch(host, \"*.apple.com\") || shExpMatch(host, \"*.icloud.com\") || shExpMatch(host, \"*.mzstatic.com\")) {{\n    return \"DIRECT\";\n  }}\n  return \"PROXY {safe_target}; DIRECT\";\n}}\n"
        )
    }
}

/// Configuration for [`MitmTrafficProxy`].
#[derive(Debug, Clone)]
pub struct MitmProxyConfig {
    /// Local listener bind address (defaults to `127.0.0.1:0`).
    pub bind_addr: SocketAddr,
    /// Optional confined directory to persist `ca_cert.pem`, `ca_cert.der`, and `0600` `ca_key.pem`.
    /// When `None`, generates an ephemeral in-memory Root CA.
    pub ca_dir: Option<PathBuf>,
    /// Maximum number of [`MitmHttpExchange`] records retained in the ring buffer.
    pub max_exchanges: usize,
    /// Additional domains to tunnel without TLS decryption (`example.com` matches exact & subdomains).
    pub bypass_domains: Vec<String>,
    /// TTL for hosts auto-detected as certificate-pinned.
    pub pinned_passthrough_ttl: Duration,
    /// Per-connection / upstream I/O timeout.
    pub io_timeout: Duration,
    /// **TEST-ONLY** flag allowing upstream connections to loopback (`127.0.0.0/8`, `::1`).
    /// MUST remain `false` in production (default: `false`).
    pub allow_loopback_upstream_for_test: bool,
    /// Additional DER-encoded CA certificates trusted for upstream TLS connections (useful for
    /// local TLS integration tests).
    pub extra_upstream_roots_der: Vec<Vec<u8>>,
    /// Optional human-readable `host:port` advertised in `/profile.mobileconfig` and `/proxy.pac`.
    pub proxy_host_hint: Option<String>,
    /// Optional proxy authentication token (`Proxy-Authorization: Basic <base64(user:token)>`).
    /// When `bind_addr` is non-loopback and this is `None`, [`MitmTrafficProxy::start`]
    /// automatically generates a 24-byte CSPRNG token so a LAN bind is never an open proxy (`B6`).
    pub proxy_auth_token: Option<String>,
    /// Allow upstream connections to private RFC 1918 / CGNAT (`100.64.0.0/10`) / IPv6 ULA
    /// (`fc00::/7`) targets (default: `false`, blocked by SSRF guard).
    pub allow_private_upstreams: bool,
}

impl Default for MitmProxyConfig {
    fn default() -> Self {
        Self {
            bind_addr: SocketAddr::from((Ipv4Addr::LOCALHOST, 0)),
            ca_dir: None,
            max_exchanges: DEFAULT_MAX_MITM_EXCHANGES,
            bypass_domains: Vec::new(),
            pinned_passthrough_ttl: DEFAULT_PINNED_PASSTHROUGH_TTL,
            io_timeout: Duration::from_secs(30),
            allow_loopback_upstream_for_test: false,
            extra_upstream_roots_der: Vec::new(),
            proxy_host_hint: None,
            proxy_auth_token: None,
            allow_private_upstreams: false,
        }
    }
}

/// One secret-redacted HTTP/HTTPS exchange captured by [`MitmTrafficProxy`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MitmHttpExchange {
    pub id: u64,
    pub timestamp_epoch_ms: u64,
    pub method: String,
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub path_redacted: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status_code: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content_type: Option<String>,
    pub duration_ms: u64,
    pub request_bytes: u64,
    pub response_bytes: u64,
    pub decrypted: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bypass_reason: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub request_headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub response_headers: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub request_body_preview: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response_body_preview: Option<String>,
}

struct ProxySharedState {
    ca: Arc<MitmCertificateAuthority>,
    config: MitmProxyConfig,
    listen_addr: SocketAddr,
    effective_auth_token: Option<String>,
    upstream_tls_config: Arc<rustls::ClientConfig>,
    exchanges: StdMutex<VecDeque<MitmHttpExchange>>,
    next_id: std::sync::atomic::AtomicU64,
    pinned_hosts: StdMutex<HashMap<String, Instant>>,
    started_at: Instant,
}

impl ProxySharedState {
    fn record_exchange(&self, mut ex: MitmHttpExchange) -> u64 {
        let id = self
            .next_id
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        ex.id = id;
        let max_len = self.config.max_exchanges.max(1);
        if let Ok(mut guard) = self.exchanges.lock() {
            while guard.len() >= max_len {
                guard.pop_front();
            }
            guard.push_back(ex);
        }
        id
    }

    fn update_tunnel_stats(
        &self,
        id: u64,
        request_bytes: u64,
        response_bytes: u64,
        duration_ms: u64,
    ) {
        if let Ok(mut guard) = self.exchanges.lock() {
            if let Some(entry) = guard.iter_mut().rev().find(|e| e.id == id) {
                entry.request_bytes = request_bytes;
                entry.response_bytes = response_bytes;
                entry.duration_ms = duration_ms;
            }
        }
    }

    fn is_pinned_passthrough(&self, host_lower: &str) -> bool {
        let ttl = self.config.pinned_passthrough_ttl;
        let now = Instant::now();
        if let Ok(mut guard) = self.pinned_hosts.lock() {
            guard.retain(|_, seen| now.saturating_duration_since(*seen) < ttl);
            return guard.contains_key(host_lower);
        }
        false
    }

    fn mark_pinned_passthrough(&self, host_lower: &str) {
        if let Ok(mut guard) = self.pinned_hosts.lock() {
            guard.insert(host_lower.to_owned(), Instant::now());
        }
    }
}

/// Async pure-Rust HTTP/1.1 & HTTPS `CONNECT` TLS-terminating MITM capture proxy.
pub struct MitmTrafficProxy;

/// Live handle to a running [`MitmTrafficProxy`]. Dropping or shutting down the handle
/// stops the accept loop AND immediately cancels all active proxy client sessions (`B6`).
pub struct MitmProxyHandle {
    state: Arc<ProxySharedState>,
    accept_task: JoinHandle<()>,
    shutdown_tx: tokio::sync::watch::Sender<bool>,
}

impl Drop for MitmProxyHandle {
    fn drop(&mut self) {
        let _ = self.shutdown_tx.send(true);
        self.accept_task.abort();
    }
}

impl MitmTrafficProxy {
    /// Start an async HTTP/HTTPS MITM proxy listening on `config.bind_addr`.
    pub async fn start(config: MitmProxyConfig) -> ProtocolResult<MitmProxyHandle> {
        let ca_dir = config.ca_dir.clone();
        let ca = tokio::task::spawn_blocking(move || match ca_dir.as_deref() {
            Some(dir) => MitmCertificateAuthority::load_or_generate(dir).map(Arc::new),
            None => MitmCertificateAuthority::generate_ephemeral().map(Arc::new),
        })
        .await
        .map_err(|e| ProtocolError::Connection(format!("MITM CA init task failed: {e}")))??;
        let upstream_tls_config = build_upstream_client_config(&config.extra_upstream_roots_der)?;
        let listener = TcpListener::bind(config.bind_addr).await?;
        let listen_addr = listener.local_addr()?;

        // Enforce a client access boundary whenever binding outside loopback (`B6`):
        // auto-generate a 24-byte CSPRNG Basic-auth token if the caller did not supply one.
        let effective_auth_token = match config
            .proxy_auth_token
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            Some(tok) => Some(tok.to_owned()),
            None if !listen_addr.ip().is_loopback() => {
                let mut raw = [0u8; 24];
                aws_lc_rs::rand::fill(&mut raw).map_err(|_| ProtocolError::Service {
                    service: "mitm_proxy".to_owned(),
                    message: "failed to generate CSPRNG MITM proxy auth token".to_owned(),
                })?;
                use base64::Engine as _;
                Some(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(raw))
            }
            None => None,
        };

        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);

        let state = Arc::new(ProxySharedState {
            ca,
            config,
            listen_addr,
            effective_auth_token,
            upstream_tls_config,
            exchanges: StdMutex::new(VecDeque::new()),
            next_id: std::sync::atomic::AtomicU64::new(0),
            pinned_hosts: StdMutex::new(HashMap::new()),
            started_at: Instant::now(),
        });

        let accept_state = Arc::clone(&state);
        let mut accept_shutdown = shutdown_rx.clone();
        let accept_task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = accept_shutdown.changed() => {
                        if *accept_shutdown.borrow() {
                            break;
                        }
                    }
                    accepted = listener.accept() => match accepted {
                        Ok((stream, _peer)) => {
                            let st = Arc::clone(&accept_state);
                            let mut conn_shutdown = shutdown_rx.clone();
                            tokio::spawn(async move {
                                tokio::select! {
                                    _ = conn_shutdown.changed() => {}
                                    res = handle_client_connection(stream, st) => {
                                        if let Err(err) = res {
                                            debug!("MITM proxy client session ended: {err}");
                                        }
                                    }
                                }
                            });
                        }
                        Err(err) => {
                            debug!("MITM proxy accept error: {err}");
                            tokio::time::sleep(Duration::from_millis(20)).await;
                        }
                    }
                }
            }
        });

        Ok(MitmProxyHandle {
            state,
            accept_task,
            shutdown_tx,
        })
    }
}

impl MitmProxyHandle {
    /// Bound local listener socket address.
    pub fn listen_addr(&self) -> SocketAddr {
        self.state.listen_addr
    }

    /// Required `Proxy-Authorization` Basic password token when bound non-loopback or explicitly
    /// configured (`None` for unauthenticated loopback-only proxy).
    pub fn proxy_auth_token(&self) -> Option<&str> {
        self.state.effective_auth_token.as_deref()
    }

    /// Reference to the active [`MitmCertificateAuthority`].
    pub fn ca(&self) -> &Arc<MitmCertificateAuthority> {
        &self.state.ca
    }

    /// Root CA certificate bytes in DER format.
    pub fn ca_cert_der(&self) -> &[u8] {
        self.state.ca.ca_cert_der()
    }

    /// Root CA certificate in PEM format.
    pub fn ca_cert_pem(&self) -> &str {
        self.state.ca.ca_cert_pem()
    }

    /// Generate the installable iOS `.mobileconfig` XML plist for this proxy's Root CA.
    pub fn ios_ca_mobileconfig(&self) -> Vec<u8> {
        let hint = self
            .state
            .config
            .proxy_host_hint
            .clone()
            .unwrap_or_else(|| self.state.listen_addr.to_string());
        self.state.ca.generate_ios_ca_mobileconfig(Some(&hint))
    }

    /// Snapshot all currently captured [`MitmHttpExchange`] entries.
    pub fn exchanges(&self) -> Vec<MitmHttpExchange> {
        self.state
            .exchanges
            .lock()
            .map(|g| g.iter().cloned().collect())
            .unwrap_or_default()
    }

    /// Clear the captured exchange buffer.
    pub fn clear_exchanges(&self) {
        if let Ok(mut guard) = self.state.exchanges.lock() {
            guard.clear();
        }
    }

    /// Currently active hosts in the auto-learned certificate-pinning passthrough cache.
    pub fn pinned_passthrough_hosts(&self) -> Vec<String> {
        let ttl = self.state.config.pinned_passthrough_ttl;
        let now = Instant::now();
        if let Ok(mut guard) = self.state.pinned_hosts.lock() {
            guard.retain(|_, seen| now.saturating_duration_since(*seen) < ttl);
            let mut hosts: Vec<String> = guard.keys().cloned().collect();
            hosts.sort();
            return hosts;
        }
        Vec::new()
    }

    /// Convert captured MITM exchanges into a unified [`TrafficCaptureReport`].
    pub fn to_traffic_report(&self) -> TrafficCaptureReport {
        report_from_mitm_exchanges(
            self.exchanges(),
            self.state.started_at.elapsed().as_millis() as u64,
        )
    }

    /// Stop the proxy listener task and immediately cancel all active client sessions (`B6`).
    pub fn shutdown(self) {
        let _ = self.shutdown_tx.send(true);
        self.accept_task.abort();
    }
}

/// Returns `true` when `host` MUST bypass TLS decryption (Apple auth/iCloud/AppStore,
/// financial/payment domains, or custom configured bypass domains).
pub fn is_sensitive_bypass_host(host: &str, custom_bypass: &[String]) -> bool {
    let lower = host
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if APPLE_BYPASS_SUFFIXES
        .iter()
        .any(|sfx| lower == *sfx || lower.ends_with(&format!(".{sfx}")))
    {
        return true;
    }
    if FINANCIAL_BYPASS_KEYWORDS
        .iter()
        .any(|kw| lower.contains(kw))
    {
        return true;
    }
    custom_bypass.iter().any(|pattern| {
        let pat = pattern
            .trim()
            .trim_start_matches("*.")
            .trim_end_matches('.')
            .to_ascii_lowercase();
        !pat.is_empty() && (lower == pat || lower.ends_with(&format!(".{pat}")))
    })
}

/// SSRF target IP validator.
///
/// Always blocks unspecified (`0.0.0.0`, `::`), link-local (`169.254.0.0/16`, `fe80::/10`),
/// multicast (`224.0.0.0/4`, `ff00::/8`), broadcast (`255.255.255.255`), RFC 1918 private ranges,
/// Tailscale/CGNAT (`100.64.0.0/10`), and IPv6 ULA (`fc00::/7`), including IPv4-mapped IPv6
/// addresses. Blocks loopback (`127.0.0.0/8`, `::1`) unless `allow_loopback_for_test == true`.
pub fn is_forbidden_upstream_ip(ip: IpAddr, allow_loopback_for_test: bool) -> bool {
    is_forbidden_upstream_ip_with_policy(ip, allow_loopback_for_test, false)
}

/// SSRF target IP validator with explicit private-network opt-in for lab environments.
pub fn is_forbidden_upstream_ip_with_policy(
    ip: IpAddr,
    allow_loopback_for_test: bool,
    allow_private_upstreams: bool,
) -> bool {
    match ip {
        IpAddr::V4(v4) => is_forbidden_ipv4(v4, allow_loopback_for_test, allow_private_upstreams),
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_forbidden_ipv4(mapped, allow_loopback_for_test, allow_private_upstreams);
            }
            if v6.is_loopback() {
                return !allow_loopback_for_test;
            }
            let seg0 = v6.segments()[0];
            let is_link_local = (seg0 & 0xFFC0) == 0xFE80;
            let is_ula = (seg0 & 0xFE00) == 0xFC00;
            v6.is_unspecified()
                || is_link_local
                || v6.is_multicast()
                || (!allow_private_upstreams && is_ula)
        }
    }
}

fn is_forbidden_ipv4(
    v4: Ipv4Addr,
    allow_loopback_for_test: bool,
    allow_private_upstreams: bool,
) -> bool {
    if v4.is_loopback() {
        return !allow_loopback_for_test;
    }
    let [a, b, _, _] = v4.octets();
    let is_cgnat = a == 100 && (64..=127).contains(&b);
    v4.is_unspecified()
        || v4.is_link_local()
        || v4.is_multicast()
        || v4.is_broadcast()
        || (!allow_private_upstreams && (v4.is_private() || is_cgnat))
}

/// Strip sensitive credential headers (`authorization`, `cookie`, `set-cookie`,
/// `proxy-authorization`, `x-api-key`, etc.) and return a deterministic lowercased header map.
pub fn redact_http_headers(headers: &[(String, String)]) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for (k, v) in headers {
        let lower = k.trim().to_ascii_lowercase();
        if lower.is_empty() || STRIPPED_HEADERS.contains(&lower.as_str()) {
            continue;
        }
        out.insert(lower, v.trim().to_owned());
    }
    out
}

/// Produce a bounded (`<= 2048` bytes) UTF-8 body preview with Bearer tokens, JWTs,
/// passwords, secrets, and OTP values scrubbed. Returns `None` for empty or binary bodies.
pub fn scrub_body_preview(bytes: &[u8], content_type: Option<&str>) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    if let Some(ct) = content_type {
        let lower = ct.to_ascii_lowercase();
        if lower.starts_with("image/")
            || lower.starts_with("video/")
            || lower.starts_with("audio/")
            || lower.contains("octet-stream")
            || lower.contains("application/pdf")
            || lower.contains("application/zip")
            || lower.contains("application/gzip")
        {
            return None;
        }
    }
    let text = std::str::from_utf8(bytes).ok()?;
    // Skip payloads with excessive binary control bytes.
    let ctrl_count = text
        .bytes()
        .filter(|&b| b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t'))
        .count();
    if ctrl_count > 4 {
        return None;
    }

    let mut scrubbed = scrub_bearer_tokens(text);
    scrubbed = scrub_jwts(&scrubbed);
    scrubbed = scrub_sensitive_kv_fields(&scrubbed);
    Some(truncate_utf8_bytes(&scrubbed, MAX_MITM_BODY_PREVIEW_BYTES))
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_owned();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s[..end].to_owned()
}

fn scrub_bearer_tokens(input: &str) -> String {
    let lower = input.to_ascii_lowercase();
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if lower[i..].starts_with("bearer ") {
            out.push_str(&input[i..i + 7]);
            i += 7;
            let start = i;
            while i < bytes.len()
                && !matches!(
                    bytes[i],
                    b' ' | b'\t' | b'\r' | b'\n' | b'"' | b'\'' | b',' | b'}' | b'&'
                )
            {
                i += 1;
            }
            if i > start {
                out.push_str("[REDACTED]");
            }
        } else {
            let ch = input[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn is_jwt_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'-' || b == b'_'
}

fn scrub_jwts(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if input[i..].starts_with("eyJ") {
            let start = i;
            let mut j = i;
            while j < bytes.len() && (is_jwt_char(bytes[j]) || bytes[j] == b'.') {
                j += 1;
            }
            let cand = &input[start..j];
            let mut segs = cand.split('.');
            let is_jwt = matches!(
                (segs.next(), segs.next(), segs.next(), segs.next()),
                (Some(h), Some(p), Some(s), None)
                    if h.len() >= 6 && p.starts_with("eyJ") && p.len() >= 6 && s.len() >= 6
            );
            if is_jwt {
                out.push_str("[REDACTED_JWT]");
                i = j;
                continue;
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn scrub_sensitive_kv_fields(input: &str) -> String {
    // Scrub JSON `"key": "value"` / `"key": 123456` and form `key=value` patterns.
    let mut out = scrub_json_sensitive_keys(input);
    out = scrub_form_sensitive_keys(&out);
    out
}

fn is_sensitive_body_key(key: &str) -> bool {
    let lower = key.trim().to_ascii_lowercase();
    SENSITIVE_BODY_KEYS
        .iter()
        .any(|needle| lower == *needle || lower.contains(needle))
}

fn scrub_json_sensitive_keys(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            let key_start = i + 1;
            let mut j = key_start;
            while j < bytes.len() && bytes[j] != b'"' {
                if bytes[j] == b'\\' && j + 1 < bytes.len() {
                    j += 2;
                } else {
                    j += 1;
                }
            }
            if j < bytes.len() && bytes[j] == b'"' {
                let key = &input[key_start..j];
                let mut k = j + 1;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b':' && is_sensitive_body_key(key) {
                    k += 1;
                    while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                        k += 1;
                    }
                    out.push_str(&input[i..k]);
                    if k < bytes.len() && bytes[k] == b'"' {
                        let mut v_end = k + 1;
                        while v_end < bytes.len() && bytes[v_end] != b'"' {
                            if bytes[v_end] == b'\\' && v_end + 1 < bytes.len() {
                                v_end += 2;
                            } else {
                                v_end += 1;
                            }
                        }
                        if v_end < bytes.len() {
                            out.push_str("\"[REDACTED]\"");
                            i = v_end + 1;
                            continue;
                        }
                    } else if k < bytes.len() && (bytes[k].is_ascii_digit() || bytes[k] == b'-') {
                        let mut v_end = k;
                        while v_end < bytes.len()
                            && !matches!(bytes[v_end], b',' | b'}' | b']' | b' ' | b'\r' | b'\n')
                        {
                            v_end += 1;
                        }
                        out.push_str("\"[REDACTED]\"");
                        i = v_end;
                        continue;
                    }
                }
            }
        }
        let ch = input[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn scrub_form_sensitive_keys(input: &str) -> String {
    if !input.contains('=')
        || input.trim_start().starts_with('{')
        || input.trim_start().starts_with('[')
    {
        return input.to_owned();
    }
    let mut parts = Vec::new();
    for pair in input.split('&') {
        if let Some((k, _v)) = pair.split_once('=') {
            if is_sensitive_body_key(k) {
                parts.push(format!("{k}=[REDACTED]"));
                continue;
            }
        }
        parts.push(pair.to_owned());
    }
    parts.join("&")
}

fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn verify_proxy_auth_headers(headers: &[(String, String)], expected_token: &str) -> bool {
    use base64::Engine as _;
    let Some(raw) = headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("proxy-authorization"))
        .map(|(_, v)| v.trim())
    else {
        return false;
    };
    let Some(b64) = raw
        .strip_prefix("Basic ")
        .or_else(|| raw.strip_prefix("basic "))
    else {
        return false;
    };
    let Ok(decoded) = base64::engine::general_purpose::STANDARD.decode(b64.trim()) else {
        return false;
    };
    let Ok(creds) = std::str::from_utf8(&decoded) else {
        return false;
    };
    let expected = expected_token.as_bytes();
    if let Some((user, pass)) = creds.split_once(':') {
        constant_time_eq_bytes(pass.as_bytes(), expected)
            || constant_time_eq_bytes(user.as_bytes(), expected)
    } else {
        constant_time_eq_bytes(creds.as_bytes(), expected)
    }
}

async fn handle_client_connection(
    mut client: TcpStream,
    state: Arc<ProxySharedState>,
) -> ProtocolResult<()> {
    let mut buf = Vec::with_capacity(4096);
    let Some((head_end, parsed)) =
        read_http_request_head(&mut client, &mut buf, state.config.io_timeout).await?
    else {
        return Ok(());
    };

    // Enforce client authentication boundary on non-loopback or token-protected proxy listeners (`B6`).
    if let Some(ref required_token) = state.effective_auth_token
        && !verify_proxy_auth_headers(&parsed.headers, required_token)
    {
        let _ = client
            .write_all(
                b"HTTP/1.1 407 Proxy Authentication Required\r\nProxy-Authenticate: Basic realm=\"agent-iphone-mitm\"\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await;
        return Ok(());
    }

    if parsed.method.eq_ignore_ascii_case("CONNECT") {
        let _leftover = buf.split_off(head_end);
        handle_connect_tunnel(client, &parsed.target, state).await
    } else {
        handle_plain_http(client, parsed, buf, head_end, state).await
    }
}

async fn handle_connect_tunnel(
    mut client: TcpStream,
    target: &str,
    state: Arc<ProxySharedState>,
) -> ProtocolResult<()> {
    let Some((host, port)) = parse_host_port(target, 443) else {
        let _ = client
            .write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await;
        return Ok(());
    };

    // SSRF & self-loop check BEFORE establishing any tunnel or sending 200.
    let resolved_addr = match resolve_and_validate_upstream(&host, port, &state).await {
        Ok(addr) => addr,
        Err(reason) => {
            debug!(host = %host, port, reason = %reason, "MITM CONNECT refused by SSRF guard");
            let body = format!("Blocked by agent-iphone MITM SSRF guard: {reason}\n");
            let resp = format!(
                "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = client.write_all(resp.as_bytes()).await;
            return Ok(());
        }
    };

    let host_lower = host.to_ascii_lowercase();
    let sensitive = is_sensitive_bypass_host(&host_lower, &state.config.bypass_domains);
    let pinned = !sensitive && state.is_pinned_passthrough(&host_lower);

    if sensitive || pinned {
        let reason = if sensitive {
            "sensitive_domain_bypass"
        } else {
            "tls_pinned_passthrough"
        };
        let started = Instant::now();
        let mut upstream = match tokio::time::timeout(
            state.config.io_timeout,
            TcpStream::connect(resolved_addr),
        )
        .await
        {
            Ok(Ok(s)) => s,
            _ => {
                let _ = client
                    .write_all(
                        b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    )
                    .await;
                return Ok(());
            }
        };

        client
            .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
            .await?;

        let ex_id = state.record_exchange(MitmHttpExchange {
            id: 0,
            timestamp_epoch_ms: now_epoch_ms(),
            method: "CONNECT".to_owned(),
            scheme: "https".to_owned(),
            host: host.clone(),
            port,
            path_redacted: "/".to_owned(),
            status_code: Some(200),
            content_type: None,
            duration_ms: 0,
            request_bytes: 0,
            response_bytes: 0,
            decrypted: false,
            bypass_reason: Some(reason.to_owned()),
            request_headers: BTreeMap::new(),
            response_headers: BTreeMap::new(),
            request_body_preview: None,
            response_body_preview: None,
        });

        let (tx_bytes, rx_bytes) = tokio::io::copy_bidirectional(&mut client, &mut upstream)
            .await
            .unwrap_or((0, 0));
        state.update_tunnel_stats(
            ex_id,
            tx_bytes,
            rx_bytes,
            started.elapsed().as_millis() as u64,
        );
        return Ok(());
    }

    // MITM TLS termination path
    client
        .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        .await?;

    let server_cfg = state.ca.server_config_for_host_async(host.clone()).await?;
    let acceptor = TlsAcceptor::from(server_cfg);
    let client_tls =
        match tokio::time::timeout(state.config.io_timeout, acceptor.accept(client)).await {
            Ok(Ok(stream)) => stream,
            Ok(Err(err)) => {
                debug!(host = %host, "TLS accept failed ({err}); caching pinned passthrough");
                state.mark_pinned_passthrough(&host_lower);
                state.record_exchange(MitmHttpExchange {
                    id: 0,
                    timestamp_epoch_ms: now_epoch_ms(),
                    method: "CONNECT".to_owned(),
                    scheme: "https".to_owned(),
                    host,
                    port,
                    path_redacted: "/".to_owned(),
                    status_code: None,
                    content_type: None,
                    duration_ms: 0,
                    request_bytes: 0,
                    response_bytes: 0,
                    decrypted: false,
                    bypass_reason: Some("tls_pinning_detected".to_owned()),
                    request_headers: BTreeMap::new(),
                    response_headers: BTreeMap::new(),
                    request_body_preview: None,
                    response_body_preview: None,
                });
                return Ok(());
            }
            Err(_) => return Ok(()),
        };

    // Connect upstream TLS using the already-validated SocketAddr.
    let upstream_tcp =
        tokio::time::timeout(state.config.io_timeout, TcpStream::connect(resolved_addr))
            .await
            .map_err(|_| {
                ProtocolError::Timeout(format!("upstream connect to {host}:{port} timed out"))
            })??;

    let server_name = ServerName::try_from(host.clone()).map_err(|e| {
        ProtocolError::InvalidArgument(format!("invalid TLS ServerName {host:?}: {e}"))
    })?;
    let connector = TlsConnector::from(Arc::clone(&state.upstream_tls_config));
    let upstream_tls = tokio::time::timeout(
        state.config.io_timeout,
        connector.connect(server_name, upstream_tcp),
    )
    .await
    .map_err(|_| {
        ProtocolError::Timeout(format!("upstream TLS handshake to {host}:{port} timed out"))
    })?
    .map_err(|e| ProtocolError::Connection(format!("upstream TLS handshake failed: {e}")))?;

    proxy_http1_exchange_loop(client_tls, upstream_tls, "https", &host, port, &state).await
}

async fn handle_plain_http(
    mut client: TcpStream,
    parsed: ParsedHttpRequest,
    mut buf: Vec<u8>,
    head_end: usize,
    state: Arc<ProxySharedState>,
) -> ProtocolResult<()> {
    let host_header = parsed
        .headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("host"))
        .map(|(_, v)| v.as_str());

    let (target_host, target_port, origin_path) =
        resolve_plain_http_target(&parsed.target, host_header);

    // Serve built-in CA / profile / PAC setup endpoints on `agent-iphone.mitm` or direct paths.
    if is_setup_request(target_host.as_deref(), &parsed.target, &origin_path) {
        serve_setup_endpoint(&mut client, &origin_path, &state).await?;
        return Ok(());
    }

    let Some(host) = target_host else {
        let _ = client
            .write_all(
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .await;
        return Ok(());
    };

    let resolved_addr = match resolve_and_validate_upstream(&host, target_port, &state).await {
        Ok(addr) => addr,
        Err(reason) => {
            let body = format!("Blocked by agent-iphone MITM SSRF guard: {reason}\n");
            let resp = format!(
                "HTTP/1.1 403 Forbidden\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            let _ = client.write_all(resp.as_bytes()).await;
            return Ok(());
        }
    };

    let started = Instant::now();
    let mut upstream =
        tokio::time::timeout(state.config.io_timeout, TcpStream::connect(resolved_addr))
            .await
            .map_err(|_| {
                ProtocolError::Timeout(format!(
                    "upstream HTTP connect to {host}:{target_port} timed out"
                ))
            })??;

    // Rewrite absolute-form proxy request line to origin-form and strip `Proxy-Connection`.
    let mut rewritten = format!("{} {} HTTP/1.1\r\n", parsed.method, origin_path).into_bytes();
    let mut has_host = false;
    for (k, v) in &parsed.headers {
        if k.eq_ignore_ascii_case("proxy-connection")
            || k.eq_ignore_ascii_case("proxy-authorization")
            || k.eq_ignore_ascii_case("connection")
        {
            continue;
        }
        if k.eq_ignore_ascii_case("host") {
            has_host = true;
        }
        rewritten.extend_from_slice(k.as_bytes());
        rewritten.extend_from_slice(b": ");
        rewritten.extend_from_slice(v.as_bytes());
        rewritten.extend_from_slice(b"\r\n");
    }
    if !has_host {
        rewritten.extend_from_slice(format!("Host: {host}\r\n").as_bytes());
    }
    rewritten.extend_from_slice(b"Connection: close\r\n\r\n");
    upstream.write_all(&rewritten).await?;

    let mut leftover = buf.split_off(head_end);
    let req_body = forward_http_body(
        &mut client,
        &mut upstream,
        &mut leftover,
        body_framing_for_request(&parsed.headers),
        state.config.io_timeout,
    )
    .await?;
    upstream.flush().await?;

    let mut resp_buf = Vec::with_capacity(4096);
    let Some((resp_head_end, resp_parsed)) =
        read_http_response_head(&mut upstream, &mut resp_buf, state.config.io_timeout).await?
    else {
        return Ok(());
    };
    let mut resp_leftover = resp_buf.split_off(resp_head_end);
    client.write_all(&resp_buf).await?;

    let resp_framing = body_framing_for_response(
        &parsed.method,
        resp_parsed.status_code,
        &resp_parsed.headers,
    );
    let resp_body = forward_http_body(
        &mut upstream,
        &mut client,
        &mut resp_leftover,
        resp_framing,
        state.config.io_timeout,
    )
    .await?;
    client.flush().await?;

    let req_ct = find_header(&parsed.headers, "content-type").map(str::to_owned);
    let resp_ct = find_header(&resp_parsed.headers, "content-type").map(str::to_owned);

    state.record_exchange(MitmHttpExchange {
        id: 0,
        timestamp_epoch_ms: now_epoch_ms(),
        method: parsed.method,
        scheme: "http".to_owned(),
        host,
        port: target_port,
        path_redacted: redact_sensitive_url_query(&origin_path),
        status_code: Some(resp_parsed.status_code),
        content_type: resp_ct.clone(),
        duration_ms: started.elapsed().as_millis() as u64,
        request_bytes: (rewritten.len() as u64).saturating_add(req_body.total_bytes),
        response_bytes: (resp_buf.len() as u64).saturating_add(resp_body.total_bytes),
        decrypted: true,
        bypass_reason: None,
        request_headers: redact_http_headers(&parsed.headers),
        response_headers: redact_http_headers(&resp_parsed.headers),
        request_body_preview: scrub_body_preview(&req_body.preview_bytes, req_ct.as_deref()),
        response_body_preview: scrub_body_preview(&resp_body.preview_bytes, resp_ct.as_deref()),
    });

    Ok(())
}

async fn proxy_http1_exchange_loop<C, U>(
    mut client: C,
    mut upstream: U,
    scheme: &str,
    host: &str,
    port: u16,
    state: &ProxySharedState,
) -> ProtocolResult<()>
where
    C: AsyncRead + AsyncWrite + Unpin,
    U: AsyncRead + AsyncWrite + Unpin,
{
    let mut client_buf = Vec::with_capacity(4096);
    let mut upstream_buf = Vec::with_capacity(4096);

    loop {
        let Some((req_head_end, req)) =
            read_http_request_head(&mut client, &mut client_buf, state.config.io_timeout).await?
        else {
            break;
        };

        let started = Instant::now();
        // B6: Strip hop-by-hop proxy headers (`Proxy-Authorization`, `Proxy-Connection`) even on
        // decrypted HTTPS requests so proxy credentials can never leak to upstream origin servers.
        let raw_head = &client_buf[..req_head_end];
        let req_line_end = raw_head
            .windows(2)
            .position(|w| w == b"\r\n")
            .unwrap_or(raw_head.len());
        let req_line = String::from_utf8_lossy(&raw_head[..req_line_end]);
        let mut forwarded_head = format!("{req_line}\r\n");
        for (name, value) in &req.headers {
            if name.eq_ignore_ascii_case("proxy-authorization")
                || name.eq_ignore_ascii_case("proxy-connection")
            {
                continue;
            }
            forwarded_head.push_str(name);
            forwarded_head.push_str(": ");
            forwarded_head.push_str(value);
            forwarded_head.push_str("\r\n");
        }
        forwarded_head.push_str("\r\n");
        let req_head_bytes = forwarded_head.into_bytes();
        client_buf.drain(..req_head_end);
        upstream.write_all(&req_head_bytes).await?;

        let req_body = forward_http_body(
            &mut client,
            &mut upstream,
            &mut client_buf,
            body_framing_for_request(&req.headers),
            state.config.io_timeout,
        )
        .await?;
        upstream.flush().await?;

        let Some((resp_head_end, resp)) =
            read_http_response_head(&mut upstream, &mut upstream_buf, state.config.io_timeout)
                .await?
        else {
            break;
        };

        let resp_head_bytes = upstream_buf[..resp_head_end].to_vec();
        upstream_buf.drain(..resp_head_end);
        client.write_all(&resp_head_bytes).await?;

        let resp_framing = body_framing_for_response(&req.method, resp.status_code, &resp.headers);
        let eof_framed = matches!(resp_framing, BodyFraming::UntilEof);
        let resp_body = forward_http_body(
            &mut upstream,
            &mut client,
            &mut upstream_buf,
            resp_framing,
            state.config.io_timeout,
        )
        .await?;
        client.flush().await?;

        let req_ct = find_header(&req.headers, "content-type").map(str::to_owned);
        let resp_ct = find_header(&resp.headers, "content-type").map(str::to_owned);
        let req_close = header_has_token(&req.headers, "connection", "close");
        let resp_close = header_has_token(&resp.headers, "connection", "close");

        state.record_exchange(MitmHttpExchange {
            id: 0,
            timestamp_epoch_ms: now_epoch_ms(),
            method: req.method,
            scheme: scheme.to_owned(),
            host: host.to_owned(),
            port,
            path_redacted: redact_sensitive_url_query(&req.target),
            status_code: Some(resp.status_code),
            content_type: resp_ct.clone(),
            duration_ms: started.elapsed().as_millis() as u64,
            request_bytes: (req_head_bytes.len() as u64).saturating_add(req_body.total_bytes),
            response_bytes: (resp_head_bytes.len() as u64).saturating_add(resp_body.total_bytes),
            decrypted: true,
            bypass_reason: None,
            request_headers: redact_http_headers(&req.headers),
            response_headers: redact_http_headers(&resp.headers),
            request_body_preview: scrub_body_preview(&req_body.preview_bytes, req_ct.as_deref()),
            response_body_preview: scrub_body_preview(&resp_body.preview_bytes, resp_ct.as_deref()),
        });

        if req_close || resp_close || eof_framed {
            break;
        }
    }

    let _ = client.shutdown().await;
    let _ = upstream.shutdown().await;
    Ok(())
}

struct ParsedHttpRequest {
    method: String,
    target: String,
    headers: Vec<(String, String)>,
}

struct ParsedHttpResponse {
    status_code: u16,
    headers: Vec<(String, String)>,
}

async fn read_http_request_head<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    timeout: Duration,
) -> ProtocolResult<Option<(usize, ParsedHttpRequest)>> {
    let mut chunk = [0u8; 2048];
    loop {
        if let Some(end) = find_header_end(buf) {
            let mut headers_storage = [httparse::EMPTY_HEADER; MAX_PARSE_HEADERS];
            let mut req = httparse::Request::new(&mut headers_storage);
            let status = req
                .parse(&buf[..end])
                .map_err(|e| ProtocolError::Connection(format!("HTTP request parse error: {e}")))?;
            if let httparse::Status::Complete(parsed_len) = status {
                let method = req.method.unwrap_or("GET").to_owned();
                let target = req.path.unwrap_or("/").to_owned();
                let headers = req
                    .headers
                    .iter()
                    .map(|h| {
                        (
                            h.name.to_owned(),
                            String::from_utf8_lossy(h.value).into_owned(),
                        )
                    })
                    .collect();
                return Ok(Some((
                    parsed_len,
                    ParsedHttpRequest {
                        method,
                        target,
                        headers,
                    },
                )));
            }
        }
        if buf.len() >= MAX_HTTP_HEAD_BYTES {
            return Err(ProtocolError::Connection(
                "HTTP request header exceeded 64 KiB".to_owned(),
            ));
        }
        let n = tokio::time::timeout(timeout, reader.read(&mut chunk))
            .await
            .map_err(|_| ProtocolError::Timeout("reading HTTP request head timed out".into()))??;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

async fn read_http_response_head<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    timeout: Duration,
) -> ProtocolResult<Option<(usize, ParsedHttpResponse)>> {
    let mut chunk = [0u8; 2048];
    loop {
        if let Some(end) = find_header_end(buf) {
            let mut headers_storage = [httparse::EMPTY_HEADER; MAX_PARSE_HEADERS];
            let mut resp = httparse::Response::new(&mut headers_storage);
            let status = resp.parse(&buf[..end]).map_err(|e| {
                ProtocolError::Connection(format!("HTTP response parse error: {e}"))
            })?;
            if let httparse::Status::Complete(parsed_len) = status {
                let status_code = resp.code.unwrap_or(200);
                let headers = resp
                    .headers
                    .iter()
                    .map(|h| {
                        (
                            h.name.to_owned(),
                            String::from_utf8_lossy(h.value).into_owned(),
                        )
                    })
                    .collect();
                return Ok(Some((
                    parsed_len,
                    ParsedHttpResponse {
                        status_code,
                        headers,
                    },
                )));
            }
        }
        if buf.len() >= MAX_HTTP_HEAD_BYTES {
            return Err(ProtocolError::Connection(
                "HTTP response header exceeded 64 KiB".to_owned(),
            ));
        }
        let n = tokio::time::timeout(timeout, reader.read(&mut chunk))
            .await
            .map_err(|_| ProtocolError::Timeout("reading HTTP response head timed out".into()))??;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

#[derive(Debug, Clone, Copy)]
enum BodyFraming {
    Empty,
    ContentLength(u64),
    Chunked,
    UntilEof,
}

struct ForwardedBody {
    total_bytes: u64,
    preview_bytes: Vec<u8>,
}

fn body_framing_for_request(headers: &[(String, String)]) -> BodyFraming {
    if header_has_token(headers, "transfer-encoding", "chunked") {
        return BodyFraming::Chunked;
    }
    if let Some(cl) =
        find_header(headers, "content-length").and_then(|v| v.trim().parse::<u64>().ok())
    {
        if cl > 0 {
            return BodyFraming::ContentLength(cl);
        }
    }
    BodyFraming::Empty
}

fn body_framing_for_response(
    req_method: &str,
    status_code: u16,
    headers: &[(String, String)],
) -> BodyFraming {
    if req_method.eq_ignore_ascii_case("HEAD")
        || (100..200).contains(&status_code)
        || status_code == 204
        || status_code == 304
    {
        return BodyFraming::Empty;
    }
    if header_has_token(headers, "transfer-encoding", "chunked") {
        return BodyFraming::Chunked;
    }
    if let Some(cl) =
        find_header(headers, "content-length").and_then(|v| v.trim().parse::<u64>().ok())
    {
        return if cl == 0 {
            BodyFraming::Empty
        } else {
            BodyFraming::ContentLength(cl)
        };
    }
    BodyFraming::UntilEof
}

async fn forward_http_body<R, W>(
    reader: &mut R,
    writer: &mut W,
    buf: &mut Vec<u8>,
    framing: BodyFraming,
    timeout: Duration,
) -> ProtocolResult<ForwardedBody>
where
    R: AsyncRead + Unpin,
    W: AsyncWrite + Unpin,
{
    let mut total_bytes = 0u64;
    let mut preview = Vec::new();
    let mut scratch = [0u8; 8192];

    match framing {
        BodyFraming::Empty => {}
        BodyFraming::ContentLength(mut remaining) => {
            while remaining > 0 {
                if !buf.is_empty() {
                    let take = (buf.len() as u64).min(remaining) as usize;
                    let slice = &buf[..take];
                    writer.write_all(slice).await?;
                    append_preview(&mut preview, slice);
                    total_bytes = total_bytes.saturating_add(take as u64);
                    remaining -= take as u64;
                    buf.drain(..take);
                    continue;
                }
                let to_read = (scratch.len() as u64).min(remaining) as usize;
                let n = tokio::time::timeout(timeout, reader.read(&mut scratch[..to_read]))
                    .await
                    .map_err(|_| ProtocolError::Timeout("HTTP body read timed out".into()))??;
                if n == 0 {
                    break;
                }
                writer.write_all(&scratch[..n]).await?;
                append_preview(&mut preview, &scratch[..n]);
                total_bytes = total_bytes.saturating_add(n as u64);
                remaining -= n as u64;
            }
        }
        BodyFraming::Chunked => {
            loop {
                let line = read_crlf_line(reader, buf, timeout).await?;
                writer.write_all(&line).await?;
                total_bytes = total_bytes.saturating_add(line.len() as u64);
                let line_str = std::str::from_utf8(&line)
                    .map_err(|e| ProtocolError::Connection(format!("invalid chunk header: {e}")))?;
                let size_hex = line_str
                    .trim_end_matches("\r\n")
                    .split(';')
                    .next()
                    .unwrap_or("")
                    .trim();
                let chunk_size = usize::from_str_radix(size_hex, 16).map_err(|e| {
                    ProtocolError::Connection(format!("invalid chunk size {size_hex:?}: {e}"))
                })?;

                if chunk_size == 0 {
                    // Forward optional trailers until empty CRLF line.
                    loop {
                        let trailer = read_crlf_line(reader, buf, timeout).await?;
                        writer.write_all(&trailer).await?;
                        total_bytes = total_bytes.saturating_add(trailer.len() as u64);
                        if trailer == b"\r\n" {
                            break;
                        }
                    }
                    break;
                }

                // Forward exact chunk_size data bytes + trailing CRLF.
                let mut rem = chunk_size;
                while rem > 0 {
                    if !buf.is_empty() {
                        let take = buf.len().min(rem);
                        writer.write_all(&buf[..take]).await?;
                        append_preview(&mut preview, &buf[..take]);
                        total_bytes = total_bytes.saturating_add(take as u64);
                        rem -= take;
                        buf.drain(..take);
                        continue;
                    }
                    let to_read = scratch.len().min(rem);
                    let n = tokio::time::timeout(timeout, reader.read(&mut scratch[..to_read]))
                        .await
                        .map_err(|_| {
                            ProtocolError::Timeout("chunk body read timed out".into())
                        })??;
                    if n == 0 {
                        return Err(ProtocolError::Connection(
                            "unexpected EOF inside HTTP chunk".into(),
                        ));
                    }
                    writer.write_all(&scratch[..n]).await?;
                    append_preview(&mut preview, &scratch[..n]);
                    total_bytes = total_bytes.saturating_add(n as u64);
                    rem -= n;
                }
                let crlf = read_exact_bytes(reader, buf, 2, timeout).await?;
                writer.write_all(&crlf).await?;
                total_bytes = total_bytes.saturating_add(2);
            }
        }
        BodyFraming::UntilEof => {
            if !buf.is_empty() {
                writer.write_all(buf).await?;
                append_preview(&mut preview, buf);
                total_bytes = total_bytes.saturating_add(buf.len() as u64);
                buf.clear();
            }
            loop {
                let n = tokio::time::timeout(timeout, reader.read(&mut scratch))
                    .await
                    .map_err(|_| ProtocolError::Timeout("HTTP EOF body read timed out".into()))??;
                if n == 0 {
                    break;
                }
                writer.write_all(&scratch[..n]).await?;
                append_preview(&mut preview, &scratch[..n]);
                total_bytes = total_bytes.saturating_add(n as u64);
            }
        }
    }

    Ok(ForwardedBody {
        total_bytes,
        preview_bytes: preview,
    })
}

async fn read_crlf_line<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    timeout: Duration,
) -> ProtocolResult<Vec<u8>> {
    let mut tmp = [0u8; 512];
    loop {
        if let Some(pos) = buf.windows(2).position(|w| w == b"\r\n") {
            let line = buf[..pos + 2].to_vec();
            buf.drain(..pos + 2);
            return Ok(line);
        }
        if buf.len() > 8192 {
            return Err(ProtocolError::Connection("HTTP chunk line too long".into()));
        }
        let n = tokio::time::timeout(timeout, reader.read(&mut tmp))
            .await
            .map_err(|_| ProtocolError::Timeout("reading chunk line timed out".into()))??;
        if n == 0 {
            return Err(ProtocolError::Connection(
                "unexpected EOF reading chunk line".into(),
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    }
}

async fn read_exact_bytes<R: AsyncRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    len: usize,
    timeout: Duration,
) -> ProtocolResult<Vec<u8>> {
    let mut tmp = [0u8; 64];
    while buf.len() < len {
        let need = (len - buf.len()).min(tmp.len());
        let n = tokio::time::timeout(timeout, reader.read(&mut tmp[..need]))
            .await
            .map_err(|_| ProtocolError::Timeout("reading chunk trailer timed out".into()))??;
        if n == 0 {
            return Err(ProtocolError::Connection(
                "unexpected EOF reading chunk CRLF".into(),
            ));
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let out = buf[..len].to_vec();
    buf.drain(..len);
    Ok(out)
}

fn append_preview(preview: &mut Vec<u8>, chunk: &[u8]) {
    if preview.len() >= RAW_BODY_CAPTURE_LIMIT {
        return;
    }
    let rem = RAW_BODY_CAPTURE_LIMIT - preview.len();
    preview.extend_from_slice(&chunk[..chunk.len().min(rem)]);
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

fn find_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    headers
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case(name))
        .map(|(_, v)| v.as_str())
}

fn header_has_token(headers: &[(String, String)], name: &str, token: &str) -> bool {
    headers
        .iter()
        .filter(|(k, _)| k.eq_ignore_ascii_case(name))
        .any(|(_, v)| {
            v.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(token))
        })
}

fn is_setup_request(host: Option<&str>, raw_target: &str, origin_path: &str) -> bool {
    if let Some(h) = host {
        if h.eq_ignore_ascii_case(MITM_SETUP_HOST) {
            return true;
        }
    }
    if raw_target.starts_with('/') {
        return matches!(
            origin_path,
            "/" | "/cert.pem" | "/cert.cer" | "/profile.mobileconfig" | "/proxy.pac"
        );
    }
    false
}

async fn serve_setup_endpoint(
    client: &mut TcpStream,
    path: &str,
    state: &ProxySharedState,
) -> ProtocolResult<()> {
    let hint = state
        .config
        .proxy_host_hint
        .clone()
        .unwrap_or_else(|| state.listen_addr.to_string());

    let (status, content_type, body): (&str, &str, Vec<u8>) = match path {
        "/cert.pem" => (
            "200 OK",
            "application/x-pem-file",
            state.ca.ca_cert_pem().as_bytes().to_vec(),
        ),
        "/cert.cer" => (
            "200 OK",
            "application/pkix-cert",
            state.ca.ca_cert_der().to_vec(),
        ),
        "/profile.mobileconfig" => (
            "200 OK",
            "application/x-apple-aspen-config",
            state.ca.generate_ios_ca_mobileconfig(Some(&hint)),
        ),
        "/proxy.pac" => (
            "200 OK",
            "application/x-ns-proxy-autoconfig",
            state.ca.generate_proxy_pac(&hint).into_bytes(),
        ),
        "/" => (
            "200 OK",
            "text/html; charset=utf-8",
            format!(
                "<!doctype html><html><head><title>agent-iphone MITM CA</title></head><body><h1>agent-iphone MITM Proxy</h1><ul><li><a href=\"/profile.mobileconfig\">Install iOS Profile (.mobileconfig)</a></li><li><a href=\"/cert.cer\">Download DER Certificate (.cer)</a></li><li><a href=\"/cert.pem\">Download PEM Certificate (.pem)</a></li><li><a href=\"/proxy.pac\">Proxy Auto-Config (proxy.pac)</a></li></ul><p>SHA-256: {}</p></body></html>",
                state.ca.ca_fingerprint_sha256()
            )
            .into_bytes(),
        ),
        _ => (
            "404 Not Found",
            "text/plain; charset=utf-8",
            b"Not Found\n".to_vec(),
        ),
    };

    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    client.write_all(head.as_bytes()).await?;
    client.write_all(&body).await?;
    client.flush().await?;
    Ok(())
}

fn resolve_plain_http_target(
    raw_target: &str,
    host_header: Option<&str>,
) -> (Option<String>, u16, String) {
    if let Some(rest) = raw_target.strip_prefix("http://") {
        let (authority, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], rest[idx..].to_owned()),
            None => (rest, "/".to_owned()),
        };
        if let Some((h, p)) = parse_host_port(authority, 80) {
            return (Some(h), p, path);
        }
    }
    let path = if raw_target.starts_with('/') {
        raw_target.to_owned()
    } else {
        format!("/{raw_target}")
    };
    if let Some(hdr) = host_header {
        if let Some((h, p)) = parse_host_port(hdr, 80) {
            return (Some(h), p, path);
        }
    }
    (None, 80, path)
}

fn parse_host_port(authority: &str, default_port: u16) -> Option<(String, u16)> {
    let trimmed = authority.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix('[') {
        let close = rest.find(']')?;
        let host = rest[..close].to_owned();
        let after = &rest[close + 1..];
        let port = if let Some(p_str) = after.strip_prefix(':') {
            p_str.parse::<u16>().ok()?
        } else if after.is_empty() {
            default_port
        } else {
            return None;
        };
        return Some((host, port));
    }
    if let Some((h, p_str)) = trimmed.rsplit_once(':') {
        if !h.contains(':') {
            let port = p_str.parse::<u16>().ok()?;
            return Some((h.to_owned(), port));
        }
    }
    Some((trimmed.to_owned(), default_port))
}

async fn resolve_and_validate_upstream(
    host: &str,
    port: u16,
    state: &ProxySharedState,
) -> Result<SocketAddr, String> {
    if port == 0 {
        return Err("port 0 is forbidden".to_owned());
    }
    let addrs: Vec<SocketAddr> = if let Ok(ip) = host.parse::<IpAddr>() {
        vec![SocketAddr::new(ip, port)]
    } else {
        tokio::net::lookup_host((host, port))
            .await
            .map_err(|e| format!("DNS resolution failed for {host}: {e}"))?
            .collect()
    };

    if addrs.is_empty() {
        return Err(format!("no DNS records for {host}"));
    }

    let listener = state.listen_addr;
    for addr in &addrs {
        if *addr == listener
            || (listener.ip().is_unspecified()
                && addr.port() == listener.port()
                && addr.ip().is_loopback())
        {
            return Err(format!("refusing self-loop upstream {addr}"));
        }
        if is_forbidden_upstream_ip_with_policy(
            addr.ip(),
            state.config.allow_loopback_upstream_for_test,
            state.config.allow_private_upstreams,
        ) {
            return Err(format!("refusing forbidden upstream IP {}", addr.ip()));
        }
    }

    Ok(addrs[0])
}

fn build_upstream_client_config(
    extra_roots_der: &[Vec<u8>],
) -> ProtocolResult<Arc<rustls::ClientConfig>> {
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    for der in extra_roots_der {
        roots.add(CertificateDer::from(der.clone())).map_err(|e| {
            ProtocolError::InvalidArgument(format!("invalid extra upstream root: {e}"))
        })?;
    }
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut cfg = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| ProtocolError::Connection(format!("rustls ClientConfig versions: {e}")))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    cfg.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Arc::new(cfg))
}

fn normalize_host(raw: &str) -> ProtocolResult<String> {
    let trimmed = raw
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('.')
        .to_ascii_lowercase();
    if trimmed.is_empty() || trimmed.len() > 253 {
        return Err(ProtocolError::InvalidArgument(format!(
            "invalid TLS host {raw:?}"
        )));
    }
    Ok(trimmed)
}

fn build_dn(common_name: &str, org: Option<&str>) -> ProtocolResult<Name> {
    let mut rdns = Vec::new();
    if let Some(o) = org {
        let mut set = SetOfVec::new();
        let val = Any::encode_from(
            &Utf8StringRef::new(o)
                .map_err(|e| ProtocolError::Connection(format!("encode O: {e}")))?,
        )
        .map_err(|e| ProtocolError::Connection(format!("encode O Any: {e}")))?;
        set.insert(AttributeTypeAndValue {
            oid: OID_ORGANIZATION,
            value: val,
        })
        .map_err(|e| ProtocolError::Connection(format!("insert O RDN: {e}")))?;
        rdns.push(RelativeDistinguishedName(set));
    }
    let mut cn_set = SetOfVec::new();
    let cn_val = Any::encode_from(
        &Utf8StringRef::new(common_name)
            .map_err(|e| ProtocolError::Connection(format!("encode CN: {e}")))?,
    )
    .map_err(|e| ProtocolError::Connection(format!("encode CN Any: {e}")))?;
    cn_set
        .insert(AttributeTypeAndValue {
            oid: OID_COMMON_NAME,
            value: cn_val,
        })
        .map_err(|e| ProtocolError::Connection(format!("insert CN RDN: {e}")))?;
    rdns.push(RelativeDistinguishedName(cn_set));
    Ok(RdnSequence(rdns))
}

fn build_p256_spki(uncompressed_pub: &[u8]) -> ProtocolResult<SubjectPublicKeyInfoOwned> {
    let curve_param = Any::encode_from(&SECP_256_R_1)
        .map_err(|e| ProtocolError::Connection(format!("encode P-256 OID param: {e}")))?;
    let bit_str = BitString::from_bytes(uncompressed_pub)
        .map_err(|e| ProtocolError::Connection(format!("encode EC pubkey BitString: {e}")))?;
    Ok(SubjectPublicKeyInfoOwned {
        algorithm: AlgorithmIdentifierOwned {
            oid: ID_EC_PUBLIC_KEY,
            parameters: Some(curve_param),
        },
        subject_public_key: bit_str,
    })
}

fn ecdsa_sha256_alg_id() -> AlgorithmIdentifierOwned {
    AlgorithmIdentifierOwned {
        oid: ECDSA_WITH_SHA_256,
        parameters: None,
    }
}

fn compute_ski(pub_key_bytes: &[u8]) -> [u8; 20] {
    let hash = Sha256::digest(pub_key_bytes);
    let mut out = [0u8; 20];
    out.copy_from_slice(&hash[..20]);
    out
}

fn random_serial_number(rng: &SystemRandom) -> ProtocolResult<SerialNumber> {
    let mut bytes = [0u8; 16];
    rng.fill(&mut bytes)
        .map_err(|e| ProtocolError::Connection(format!("serial RNG failed: {e}")))?;
    bytes[0] &= 0x7F;
    if bytes.iter().all(|&b| b == 0) {
        bytes[15] = 1;
    }
    SerialNumber::new(&bytes)
        .map_err(|e| ProtocolError::Connection(format!("encode serial number: {e}")))
}

fn system_time_to_x509_time(st: SystemTime) -> ProtocolResult<Time> {
    let dt = DateTime::from_system_time(st)
        .map_err(|e| ProtocolError::Connection(format!("invalid X.509 time: {e}")))?;
    if dt.year() <= 2049 {
        Ok(Time::UtcTime(UtcTime::from_date_time(dt).map_err(|e| {
            ProtocolError::Connection(format!("encode UtcTime: {e}"))
        })?))
    } else {
        Ok(Time::GeneralTime(GeneralizedTime::from_date_time(dt)))
    }
}

fn sign_tbs_certificate(
    tbs: TbsCertificate,
    issuer_key: &EcdsaKeyPair,
    rng: &SystemRandom,
) -> ProtocolResult<Vec<u8>> {
    let tbs_der = tbs
        .to_der()
        .map_err(|e| ProtocolError::Connection(format!("encode TBSCertificate: {e}")))?;
    let sig = issuer_key
        .sign(rng, &tbs_der)
        .map_err(|e| ProtocolError::Connection(format!("sign TBSCertificate: {e}")))?;
    let sig_bits = BitString::from_bytes(sig.as_ref())
        .map_err(|e| ProtocolError::Connection(format!("encode signature BitString: {e}")))?;
    let cert = Certificate {
        tbs_certificate: tbs,
        signature_algorithm: ecdsa_sha256_alg_id(),
        signature: sig_bits,
    };
    cert.to_der()
        .map_err(|e| ProtocolError::Connection(format!("encode Certificate DER: {e}")))
}

fn write_owner_only_sync(path: &Path, data: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::io::Write;
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
        f.write_all(data)?;
        f.flush()
    }
    #[cfg(not(unix))]
    {
        std::fs::write(path, data)
    }
}

fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis().min(u128::from(u64::MAX)) as u64)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::Ipv6Addr;

    #[test]
    fn ca_generates_valid_x509v3_and_ios_mobileconfig_plist() {
        let ca = MitmCertificateAuthority::generate_ephemeral().unwrap();
        let parsed = Certificate::from_der(ca.ca_cert_der()).unwrap();
        assert_eq!(parsed.tbs_certificate.version, Version::V3);
        let (bc_crit, bc): (bool, BasicConstraints) =
            parsed.tbs_certificate.get().unwrap().unwrap();
        assert!(bc_crit);
        assert!(bc.ca);
        let (_, ku): (bool, KeyUsage) = parsed.tbs_certificate.get().unwrap().unwrap();
        assert!(ku.key_cert_sign());
        assert!(ku.crl_sign());

        let mobileconfig = ca.generate_ios_ca_mobileconfig(Some("192.168.1.5:8080"));
        let plist_val: plist::Value = plist::from_bytes(&mobileconfig).unwrap();
        let dict = plist_val.as_dictionary().unwrap();
        assert_eq!(
            dict.get("PayloadType").and_then(plist::Value::as_string),
            Some("Configuration")
        );
        let content = dict
            .get("PayloadContent")
            .and_then(plist::Value::as_array)
            .unwrap();
        assert_eq!(content.len(), 1);
        let root_entry = content[0].as_dictionary().unwrap();
        assert_eq!(
            root_entry
                .get("PayloadType")
                .and_then(plist::Value::as_string),
            Some("com.apple.security.root")
        );
        assert_eq!(
            root_entry
                .get("PayloadContent")
                .and_then(plist::Value::as_data),
            Some(ca.ca_cert_der())
        );
    }

    #[test]
    fn ca_persists_with_0600_key_and_reloads() {
        let tmp = tempfile::tempdir().unwrap();
        let ca1 = MitmCertificateAuthority::load_or_generate(tmp.path()).unwrap();
        assert!(tmp.path().join("ca_cert.pem").exists());
        assert!(tmp.path().join("ca_cert.der").exists());
        let key_path = tmp.path().join("ca_key.pem");
        assert!(key_path.exists());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&key_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let ca2 = MitmCertificateAuthority::load_or_generate(tmp.path()).unwrap();
        assert_eq!(ca1.ca_cert_der(), ca2.ca_cert_der());
        assert_eq!(ca1.ca_fingerprint_sha256(), ca2.ca_fingerprint_sha256());
    }

    #[test]
    fn leaf_signer_sets_dns_and_ip_sans_and_caches() {
        let ca = MitmCertificateAuthority::generate_ephemeral().unwrap();
        let (dns_der, _) = ca.issue_leaf_certificate("api.example.com").unwrap();
        let dns_cert = Certificate::from_der(&dns_der).unwrap();
        let (_, san): (bool, SubjectAltName) = dns_cert.tbs_certificate.get().unwrap().unwrap();
        assert!(
            matches!(san.0.first(), Some(GeneralName::DnsName(n)) if n.as_str() == "api.example.com")
        );

        let (ip_der, _) = ca.issue_leaf_certificate("127.0.0.1").unwrap();
        let ip_cert = Certificate::from_der(&ip_der).unwrap();
        let (_, ip_san): (bool, SubjectAltName) = ip_cert.tbs_certificate.get().unwrap().unwrap();
        assert!(
            matches!(ip_san.0.first(), Some(GeneralName::IpAddress(b)) if b.as_bytes() == [127, 0, 0, 1])
        );

        let cfg1 = ca.server_config_for_host("api.example.com").unwrap();
        let cfg2 = ca.server_config_for_host("API.EXAMPLE.COM").unwrap();
        assert!(Arc::ptr_eq(&cfg1, &cfg2));
        assert_eq!(ca.leaf_cache.lock().unwrap().len(), 1);
    }

    #[test]
    fn ssrf_and_sensitive_bypass_rules_work() {
        // Loopback refused in production, allowed only in test mode
        assert!(is_forbidden_upstream_ip(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            false
        ));
        assert!(!is_forbidden_upstream_ip(
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            true
        ));
        assert!(is_forbidden_upstream_ip(
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            false
        ));
        assert!(!is_forbidden_upstream_ip(
            IpAddr::V6(Ipv6Addr::LOCALHOST),
            true
        ));

        // Cloud metadata, unspecified, multicast ALWAYS refused even with test loopback
        assert!(is_forbidden_upstream_ip(
            IpAddr::V4(Ipv4Addr::new(169, 254, 169, 254)),
            true
        ));
        assert!(is_forbidden_upstream_ip(
            IpAddr::V4(Ipv4Addr::UNSPECIFIED),
            true
        ));
        assert!(is_forbidden_upstream_ip(
            IpAddr::V6(Ipv6Addr::UNSPECIFIED),
            true
        ));
        assert!(is_forbidden_upstream_ip(
            "fe80::1".parse::<IpAddr>().unwrap(),
            true
        ));
        assert!(is_forbidden_upstream_ip(
            "::ffff:169.254.169.254".parse::<IpAddr>().unwrap(),
            true
        ));
        assert!(is_forbidden_upstream_ip(
            "::ffff:127.0.0.1".parse::<IpAddr>().unwrap(),
            false
        ));
        assert!(!is_forbidden_upstream_ip(
            IpAddr::V4(Ipv4Addr::new(93, 184, 216, 34)),
            false
        ));

        // Sensitive hosts
        assert!(is_sensitive_bypass_host("idmsa.apple.com", &[]));
        assert!(is_sensitive_bypass_host("p12-caldav.icloud.com", &[]));
        assert!(is_sensitive_bypass_host("is1-ssl.mzstatic.com", &[]));
        assert!(is_sensitive_bypass_host("api.kakaobank.com", &[]));
        assert!(is_sensitive_bypass_host("api.kakaopay.com", &[]));
        assert!(is_sensitive_bypass_host("api.toss.im", &[]));
        assert!(is_sensitive_bypass_host(
            "custom.internal.corp",
            &["internal.corp".into()]
        ));
        assert!(!is_sensitive_bypass_host("api.example.com", &[]));
    }

    #[test]
    fn scrubs_headers_and_body_secrets() {
        let headers = redact_http_headers(&[
            ("Authorization".into(), "Bearer secret".into()),
            ("Cookie".into(), "sid=abc".into()),
            ("Set-Cookie".into(), "sid=def".into()),
            ("Proxy-Authorization".into(), "Basic xxx".into()),
            ("X-Api-Key".into(), "k_live_123".into()),
            ("Content-Type".into(), "application/json".into()),
        ]);
        assert_eq!(headers.len(), 1);
        assert_eq!(
            headers.get("content-type").map(String::as_str),
            Some("application/json")
        );

        let body = br#"{"password":"MySecret123","otp":482910,"auth":"Bearer abc.def.ghi","jwt":"eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c","ok":"visible"}"#;
        let preview = scrub_body_preview(body, Some("application/json")).unwrap();
        assert!(!preview.contains("MySecret123"));
        assert!(!preview.contains("482910"));
        assert!(!preview.contains("abc.def.ghi"));
        assert!(!preview.contains("SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"));
        assert!(preview.contains("[REDACTED]"));
        assert!(preview.contains("[REDACTED_JWT]"));
        assert!(preview.contains("\"ok\":\"visible\""));

        // Binary content-type is skipped
        assert!(scrub_body_preview(b"hello", Some("image/png")).is_none());
    }

    async fn spawn_local_tls_upstream(
        host_san: &str,
        response_body: &'static str,
    ) -> (SocketAddr, Vec<u8>, JoinHandle<()>) {
        let upstream_ca = MitmCertificateAuthority::generate_ephemeral().unwrap();
        let server_cfg = upstream_ca.server_config_for_host(host_san).unwrap();
        let acceptor = TlsAcceptor::from(server_cfg);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let ca_der = upstream_ca.ca_cert_der().to_vec();

        let task = tokio::spawn(async move {
            loop {
                let Ok((tcp, _)) = listener.accept().await else {
                    break;
                };
                let acc = acceptor.clone();
                tokio::spawn(async move {
                    let Ok(mut tls) = acc.accept(tcp).await else {
                        return;
                    };
                    let mut buf = Vec::new();
                    let Ok(Some((head_end, req))) =
                        read_http_request_head(&mut tls, &mut buf, Duration::from_secs(5)).await
                    else {
                        return;
                    };
                    buf.drain(..head_end);
                    let mut sink = tokio::io::sink();
                    let _ = forward_http_body(
                        &mut tls,
                        &mut sink,
                        &mut buf,
                        body_framing_for_request(&req.headers),
                        Duration::from_secs(5),
                    )
                    .await;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nSet-Cookie: upstream=secret\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        response_body.len(),
                        response_body
                    );
                    let _ = tls.write_all(resp.as_bytes()).await;
                    let _ = tls.flush().await;
                    let _ = tls.shutdown().await;
                });
            }
        });
        (addr, ca_der, task)
    }

    #[tokio::test]
    async fn end_to_end_https_connect_mitm_capture_and_redaction() {
        let (upstream_addr, upstream_ca_der, upstream_task) = spawn_local_tls_upstream(
            "127.0.0.1",
            r#"{"status":"ok","access_token":"tok_secret_999"}"#,
        )
        .await;

        let proxy = MitmTrafficProxy::start(MitmProxyConfig {
            allow_loopback_upstream_for_test: true,
            extra_upstream_roots_der: vec![upstream_ca_der],
            ..Default::default()
        })
        .await
        .unwrap();

        // Client trusts ONLY the MITM proxy's Root CA!
        let mut client_roots = rustls::RootCertStore::empty();
        client_roots
            .add(CertificateDer::from(proxy.ca_cert_der().to_vec()))
            .unwrap();
        let client_tls_cfg = Arc::new(
            rustls::ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(client_roots)
            .with_no_client_auth(),
        );

        let mut tcp = TcpStream::connect(proxy.listen_addr()).await.unwrap();
        let connect_req = format!(
            "CONNECT 127.0.0.1:{} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\n\r\n",
            upstream_addr.port(),
            upstream_addr.port()
        );
        tcp.write_all(connect_req.as_bytes()).await.unwrap();
        let mut resp_line = [0u8; 64];
        let n = tcp.read(&mut resp_line).await.unwrap();
        assert!(
            std::str::from_utf8(&resp_line[..n])
                .unwrap()
                .starts_with("HTTP/1.1 200")
        );

        let connector = TlsConnector::from(client_tls_cfg);
        let sni = ServerName::try_from("127.0.0.1").unwrap();
        let mut tls = connector.connect(sni, tcp).await.unwrap();

        let req_body = r#"{"password":"top_secret_pw","user":"alice"}"#;
        let http_req = format!(
            "POST /v1/login?token=leakme&lang=en HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nAuthorization: Bearer super_secret_token\r\nCookie: sid=mycookie\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            upstream_addr.port(),
            req_body.len(),
            req_body
        );
        tls.write_all(http_req.as_bytes()).await.unwrap();
        tls.flush().await.unwrap();

        let mut raw_resp = Vec::new();
        tls.read_to_end(&mut raw_resp).await.unwrap();
        let resp_text = String::from_utf8(raw_resp).unwrap();
        assert!(resp_text.contains("200 OK"));
        assert!(resp_text.contains("tok_secret_999"));

        // Allow proxy task a brief moment to record exchange.
        tokio::time::sleep(Duration::from_millis(40)).await;
        let exchanges = proxy.exchanges();
        assert_eq!(exchanges.len(), 1);
        let ex = &exchanges[0];
        assert!(ex.decrypted);
        assert_eq!(ex.method, "POST");
        assert_eq!(ex.scheme, "https");
        assert_eq!(ex.status_code, Some(200));
        assert_eq!(ex.path_redacted, "/v1/login?token=[REDACTED]&lang=en");
        assert!(!ex.request_headers.contains_key("authorization"));
        assert!(!ex.request_headers.contains_key("cookie"));
        assert!(!ex.response_headers.contains_key("set-cookie"));
        let req_prev = ex.request_body_preview.as_deref().unwrap();
        assert!(!req_prev.contains("top_secret_pw"));
        assert!(req_prev.contains("\"user\":\"alice\""));
        let resp_prev = ex.response_body_preview.as_deref().unwrap();
        assert!(!resp_prev.contains("tok_secret_999"));
        assert!(resp_prev.contains("\"status\":\"ok\""));

        let report = proxy.to_traffic_report();
        assert_eq!(report.capture_source.as_deref(), Some("mitm_proxy"));
        assert_eq!(report.http_exchanges.len(), 1);
        assert_eq!(report.packets_captured, 1);

        upstream_task.abort();
        proxy.shutdown();
    }

    #[tokio::test]
    async fn ssrf_blocks_loopback_by_default() {
        let proxy = MitmTrafficProxy::start(MitmProxyConfig::default())
            .await
            .unwrap();
        let mut tcp = TcpStream::connect(proxy.listen_addr()).await.unwrap();
        tcp.write_all(b"CONNECT 127.0.0.1:443 HTTP/1.1\r\nHost: 127.0.0.1:443\r\n\r\n")
            .await
            .unwrap();
        let mut resp = Vec::new();
        tcp.read_to_end(&mut resp).await.unwrap();
        let text = String::from_utf8_lossy(&resp);
        assert!(text.starts_with("HTTP/1.1 403 Forbidden"));
        proxy.shutdown();
    }

    #[tokio::test]
    async fn sensitive_host_and_cert_pinning_passthrough() {
        // 1. Sensitive bypass via custom bypass_domains ("127.0.0.1"): client trusts ONLY upstream CA
        //    (NOT MITM CA) and succeeds directly because proxy does raw TCP passthrough!
        let (upstream_addr, upstream_ca_der, upstream_task) =
            spawn_local_tls_upstream("127.0.0.1", r#"{"bank":"ok"}"#).await;

        let proxy = MitmTrafficProxy::start(MitmProxyConfig {
            allow_loopback_upstream_for_test: true,
            bypass_domains: vec!["127.0.0.1".into()],
            ..Default::default()
        })
        .await
        .unwrap();

        let mut upstream_roots = rustls::RootCertStore::empty();
        upstream_roots
            .add(CertificateDer::from(upstream_ca_der.clone()))
            .unwrap();
        let upstream_only_client = Arc::new(
            rustls::ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::aws_lc_rs::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .unwrap()
            .with_root_certificates(upstream_roots)
            .with_no_client_auth(),
        );

        let mut tcp = TcpStream::connect(proxy.listen_addr()).await.unwrap();
        tcp.write_all(
            format!(
                "CONNECT 127.0.0.1:{} HTTP/1.1\r\n\r\n",
                upstream_addr.port()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
        let mut buf = [0u8; 64];
        let n = tcp.read(&mut buf).await.unwrap();
        assert!(
            std::str::from_utf8(&buf[..n])
                .unwrap()
                .starts_with("HTTP/1.1 200")
        );

        let mut tls = TlsConnector::from(Arc::clone(&upstream_only_client))
            .connect(ServerName::try_from("127.0.0.1").unwrap(), tcp)
            .await
            .unwrap();
        tls.write_all(b"GET /balance HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut raw = Vec::new();
        tls.read_to_end(&mut raw).await.unwrap();
        assert!(String::from_utf8_lossy(&raw).contains(r#"{"bank":"ok"}"#));

        tokio::time::sleep(Duration::from_millis(40)).await;
        let exs = proxy.exchanges();
        assert_eq!(exs.len(), 1);
        assert!(!exs[0].decrypted);
        assert_eq!(
            exs[0].bypass_reason.as_deref(),
            Some("sensitive_domain_bypass")
        );
        proxy.shutdown();

        // 2. Automatic certificate-pinning passthrough: proxy without bypass tries MITM first;
        //    client trusting only upstream CA rejects MITM cert -> proxy remembers host -> 2nd
        //    CONNECT succeeds via raw TCP passthrough!
        let proxy2 = MitmTrafficProxy::start(MitmProxyConfig {
            allow_loopback_upstream_for_test: true,
            ..Default::default()
        })
        .await
        .unwrap();

        let mut tcp1 = TcpStream::connect(proxy2.listen_addr()).await.unwrap();
        tcp1.write_all(
            format!(
                "CONNECT 127.0.0.1:{} HTTP/1.1\r\n\r\n",
                upstream_addr.port()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
        let _ = tcp1.read(&mut buf).await.unwrap();
        let first_err = TlsConnector::from(Arc::clone(&upstream_only_client))
            .connect(ServerName::try_from("127.0.0.1").unwrap(), tcp1)
            .await;
        assert!(first_err.is_err());

        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(proxy2.pinned_passthrough_hosts(), vec!["127.0.0.1"]);

        // Second CONNECT transparently passes through to upstream!
        let mut tcp2 = TcpStream::connect(proxy2.listen_addr()).await.unwrap();
        tcp2.write_all(
            format!(
                "CONNECT 127.0.0.1:{} HTTP/1.1\r\n\r\n",
                upstream_addr.port()
            )
            .as_bytes(),
        )
        .await
        .unwrap();
        let _ = tcp2.read(&mut buf).await.unwrap();
        let mut tls2 = TlsConnector::from(upstream_only_client)
            .connect(ServerName::try_from("127.0.0.1").unwrap(), tcp2)
            .await
            .unwrap();
        tls2.write_all(b"GET /pin HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut raw2 = Vec::new();
        tls2.read_to_end(&mut raw2).await.unwrap();
        assert!(String::from_utf8_lossy(&raw2).contains(r#"{"bank":"ok"}"#));

        tokio::time::sleep(Duration::from_millis(40)).await;
        let exs2 = proxy2.exchanges();
        assert!(
            exs2.iter()
                .any(|e| !e.decrypted
                    && e.bypass_reason.as_deref() == Some("tls_pinned_passthrough"))
        );

        upstream_task.abort();
        proxy2.shutdown();
    }

    #[tokio::test]
    async fn serves_setup_mobileconfig_cert_and_pac_over_http() {
        let proxy = MitmTrafficProxy::start(MitmProxyConfig::default())
            .await
            .unwrap();
        for (path, expected_ct) in [
            ("/profile.mobileconfig", "application/x-apple-aspen-config"),
            ("/cert.pem", "application/x-pem-file"),
            ("/cert.cer", "application/pkix-cert"),
            ("/proxy.pac", "application/x-ns-proxy-autoconfig"),
        ] {
            let mut tcp = TcpStream::connect(proxy.listen_addr()).await.unwrap();
            let req = format!(
                "GET http://{MITM_SETUP_HOST}{path} HTTP/1.1\r\nHost: {MITM_SETUP_HOST}\r\nConnection: close\r\n\r\n"
            );
            tcp.write_all(req.as_bytes()).await.unwrap();
            let mut resp = Vec::new();
            tcp.read_to_end(&mut resp).await.unwrap();
            let head_end = find_header_end(&resp).unwrap();
            let head = std::str::from_utf8(&resp[..head_end]).unwrap();
            assert!(
                head.starts_with("HTTP/1.1 200 OK"),
                "path={path} head={head}"
            );
            assert!(head.contains(expected_ct), "path={path} head={head}");
            assert!(!resp[head_end..].is_empty());
        }
        proxy.shutdown();
    }

    #[tokio::test]
    async fn b6_enforces_private_ip_ssrf_proxy_auth_and_active_session_cancellation() {
        // 1. Private RFC 1918, Tailscale CGNAT (100.64.0.0/10), and IPv6 ULA (fc00::/7) are blocked by default.
        for private_ip in [
            "10.0.0.1",
            "172.16.5.1",
            "192.168.1.10",
            "100.64.0.42",
            "fc00::1",
            "fd12:3456::1",
        ] {
            let ip: IpAddr = private_ip.parse().unwrap();
            assert!(
                is_forbidden_upstream_ip(ip, true),
                "private IP {private_ip} must be blocked by default"
            );
            assert!(
                !is_forbidden_upstream_ip_with_policy(ip, true, true),
                "private IP {private_ip} allowed only when allow_private_upstreams=true"
            );
        }

        // 2. Proxy auth token enforces 407 Proxy Authentication Required when missing/wrong.
        let cfg = MitmProxyConfig {
            proxy_auth_token: Some("secret-proxy-tok".to_owned()),
            ..Default::default()
        };
        let proxy = MitmTrafficProxy::start(cfg).await.unwrap();
        assert_eq!(proxy.proxy_auth_token(), Some("secret-proxy-tok"));

        let mut unauth = TcpStream::connect(proxy.listen_addr()).await.unwrap();
        unauth
            .write_all(b"GET http://agent-iphone.mitm/cert.pem HTTP/1.1\r\nHost: agent-iphone.mitm\r\nConnection: close\r\n\r\n")
            .await
            .unwrap();
        let mut resp = Vec::new();
        unauth.read_to_end(&mut resp).await.unwrap();
        let resp_str = String::from_utf8_lossy(&resp);
        assert!(
            resp_str.starts_with("HTTP/1.1 407 Proxy Authentication Required"),
            "expected 407, got: {resp_str}"
        );

        // 3. Shutdown immediately cancels idle/active connected proxy client tasks (`B6`).
        let mut held = TcpStream::connect(proxy.listen_addr()).await.unwrap();
        proxy.shutdown();
        let mut eof_buf = [0u8; 8];
        let res = tokio::time::timeout(Duration::from_secs(2), held.read(&mut eof_buf))
            .await
            .expect("active client socket must close promptly on proxy shutdown");
        assert_eq!(res.unwrap_or(0), 0);
    }

    #[tokio::test]
    async fn r6_https_mitm_strips_proxy_authorization_before_forwarding_upstream() {
        let ca = Arc::new(MitmCertificateAuthority::generate_ephemeral().unwrap());
        let state = ProxySharedState {
            ca,
            config: MitmProxyConfig::default(),
            listen_addr: "127.0.0.1:0".parse().unwrap(),
            effective_auth_token: None,
            upstream_tls_config: build_upstream_client_config(&[]).unwrap(),
            exchanges: StdMutex::new(VecDeque::new()),
            next_id: std::sync::atomic::AtomicU64::new(1),
            pinned_hosts: StdMutex::new(HashMap::new()),
            started_at: Instant::now(),
        };

        let (mut client_side, proxy_client_side) = tokio::io::duplex(8192);
        let (proxy_upstream_side, mut upstream_side) = tokio::io::duplex(8192);

        let proxy_task = tokio::spawn(async move {
            proxy_http1_exchange_loop(
                proxy_client_side,
                proxy_upstream_side,
                "https",
                "api.example.com",
                443,
                &state,
            )
            .await
        });

        let raw_req = concat!(
            "GET /v1/profile HTTP/1.1\r\n",
            "Host: api.example.com\r\n",
            "Proxy-Authorization: Basic c2VjcmV0OnRva2Vu\r\n",
            "Proxy-Connection: keep-alive\r\n",
            "X-Custom-Header: keep-me\r\n",
            "Connection: close\r\n",
            "\r\n"
        );
        client_side.write_all(raw_req.as_bytes()).await.unwrap();

        let mut upstream_buf = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let n = upstream_side.read(&mut chunk).await.unwrap();
            assert!(n > 0);
            upstream_buf.extend_from_slice(&chunk[..n]);
            if find_header_end(&upstream_buf).is_some() {
                break;
            }
        }
        let forwarded = String::from_utf8_lossy(&upstream_buf);
        assert!(forwarded.starts_with("GET /v1/profile HTTP/1.1\r\n"));
        assert!(forwarded.contains("X-Custom-Header: keep-me\r\n"));
        assert!(
            !forwarded
                .to_ascii_lowercase()
                .contains("proxy-authorization"),
            "decrypted HTTPS upstream MUST NOT receive Proxy-Authorization: {forwarded}"
        );
        assert!(
            !forwarded.to_ascii_lowercase().contains("proxy-connection"),
            "decrypted HTTPS upstream MUST NOT receive Proxy-Connection: {forwarded}"
        );

        upstream_side
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
            .await
            .unwrap();
        let mut client_resp = Vec::new();
        client_side.read_to_end(&mut client_resp).await.unwrap();
        assert!(String::from_utf8_lossy(&client_resp).ends_with("ok"));
        proxy_task.await.unwrap().unwrap();
    }
}
