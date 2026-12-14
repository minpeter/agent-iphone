//! Standalone usbmuxd replacement backed by the embedded muxer.
//!
//! ```text
//! muxd --socket /run/user/1000/agent-iphone/usbmuxd.sock
//! muxd --tcp 127.0.0.1:27015
//! USBMUXD_SOCKET_ADDRESS=UNIX:/run/user/1000/agent-iphone/usbmuxd.sock idevice_id -l
//! ```

use agent_iphone_mux::{PairRecordStore, RunningServer};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .init();

    let mut socket = None;
    let mut tcp = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--socket" => socket = args.next(),
            "--tcp" => tcp = args.next(),
            "--help" => {
                println!("usage: muxd [--socket PATH | --tcp HOST:PORT]");
                return Ok(());
            }
            other => return Err(format!("unknown argument {other:?}").into()),
        }
    }

    let store = PairRecordStore::default();
    println!("pair records: {}", store.dir().display());

    let server = match (socket, tcp) {
        (_, Some(addr)) => {
            let addr: std::net::SocketAddr = addr.parse()?;
            RunningServer::bind_tcp(addr, store).await?
        }
        (Some(path), None) => {
            #[cfg(unix)]
            {
                RunningServer::bind_unix(path, store).await?
            }
            #[cfg(not(unix))]
            {
                let _ = path;
                return Err(
                    "UNIX sockets are not supported on this platform; pass --tcp HOST:PORT".into(),
                );
            }
        }
        (None, None) => {
            #[cfg(unix)]
            {
                let runtime_dir = dirs::runtime_dir()
                    .or_else(dirs::cache_dir)
                    .unwrap_or_else(std::env::temp_dir);
                let path = runtime_dir.join("agent-iphone").join("usbmuxd.sock");
                RunningServer::bind_unix(path, store).await?
            }
            #[cfg(not(unix))]
            {
                let addr: std::net::SocketAddr = "127.0.0.1:27015".parse()?;
                RunningServer::bind_tcp(addr, store).await?
            }
        }
    };

    println!("endpoint: {}", server.endpoint());
    if let Some(path) = server.socket_path() {
        println!("USBMUXD_SOCKET_ADDRESS=UNIX:{}", path.display());
    }
    server.serve().await?;
    Ok(())
}
