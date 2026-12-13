//! Diagnostic probe for the embedded muxer.
//!
//! Proves out the USB transport and the fake-TCP mux without any dependency on
//! a system `usbmuxd`:
//!
//! ```text
//! mux-probe list
//! mux-probe probe --port 62078
//! ```

use std::time::Duration;

use agent_iphone_mux::MuxSession;
use agent_iphone_mux::usb::{UsbAccess, check_usb_access, list_apple_devices};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let command = args.first().map(String::as_str).unwrap_or("probe");

    match command {
        "list" => list().await?,
        "probe" => probe(&args[1..]).await?,
        other => {
            eprintln!("unknown command {other:?}; expected `list` or `probe`");
            std::process::exit(2);
        }
    }
    Ok(())
}

async fn list() -> Result<(), Box<dyn std::error::Error>> {
    let devices = list_apple_devices().await?;
    if devices.is_empty() {
        println!("no Apple devices attached over USB");
        return Ok(());
    }
    for device in devices {
        let access = match check_usb_access(&device) {
            UsbAccess::Ok => "read-write",
            UsbAccess::Denied => "PERMISSION DENIED - install contrib/90-agent-iphone.rules",
            UsbAccess::NotApplicable => "unknown",
        };
        println!(
            "{}  pid=0x{:04x}  bus={} addr={}  location=0x{:08x}  access={access}",
            device.udid, device.product_id, device.bus, device.address, device.location_id
        );
    }
    Ok(())
}

async fn probe(args: &[String]) -> Result<(), Box<dyn std::error::Error>> {
    let mut udid: Option<String> = None;
    let mut port: u16 = 62078;
    let mut index = 0;
    while index < args.len() {
        match args[index].as_str() {
            "--udid" => {
                udid = args.get(index + 1).cloned();
                index += 2;
            }
            "--port" => {
                port = args
                    .get(index + 1)
                    .and_then(|p| p.parse().ok())
                    .unwrap_or(port);
                index += 2;
            }
            other => return Err(format!("unknown flag {other:?}").into()),
        }
    }

    println!(
        "opening mux session{}",
        udid.as_deref()
            .map(|u| format!(" for {u}"))
            .unwrap_or_default()
    );
    let mut session = MuxSession::open(udid.as_deref()).await?;
    let handshake = session.negotiated().expect("handshake ran during open");
    println!(
        "handshake ok: device speaks mux {}.{}  udid={}",
        handshake.major,
        handshake.minor,
        session.device().udid
    );

    println!("connecting to device port {port}");
    let source_port = session.connect(port).await?;
    let connection = session.connection(source_port).expect("just established");
    println!(
        "port {port} open: host port {} -> device port {} (rx window {})",
        connection.source_port, connection.dest_port, connection.rx_window
    );

    // Give the device a moment; lockdownd sends nothing until the client
    // starts a TLS handshake, so an empty read here is the expected result.
    match session.next_data(Duration::from_millis(500)).await {
        Ok(Some((port, data))) => println!(
            "device sent {} bytes on port {port}: {:02x?}",
            data.len(),
            &data[..data.len().min(32)]
        ),
        Ok(None) => println!("no unsolicited bytes (expected for a TLS-only port)"),
        Err(e) => println!("read error: {e}"),
    }

    Ok(())
}
