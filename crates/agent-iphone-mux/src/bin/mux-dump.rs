//! Raw USB hexdump of the Apple mux link, bypassing all decoding.
//!
//! `mux-dump`         handshake only
//! `mux-dump --syn`   handshake, then a fake-TCP SYN to port 62078

use std::time::Duration;

use agent_iphone_mux::frame::{MuxPacket, TcpHeader, VersionHeader, tcp_flags};
use agent_iphone_mux::usb::UsbMuxDevice;

fn hex(bytes: &[u8]) -> String {
    bytes
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn describe(chunk: &[u8]) {
    if chunk.len() < 8 {
        return;
    }
    let proto = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    let len = u32::from_be_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
    print!("     header: protocol={proto} length={len}");
    if chunk.len() >= 16 {
        let magic = u32::from_be_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
        let tx = u16::from_be_bytes([chunk[12], chunk[13]]);
        let rx = u16::from_be_bytes([chunk[14], chunk[15]]);
        print!(" magic=0x{magic:08x} tx_seq={tx} rx_seq={rx}");
    }
    if chunk.len() >= 24 && (proto == 6 || chunk.len() >= 36) {
        // Try both possible tcp offsets so a framing mismatch is obvious.
        for (label, off) in [("at 8", 8usize), ("at 16", 16usize)] {
            if chunk.len() >= off + 20 {
                let sport = u16::from_be_bytes([chunk[off], chunk[off + 1]]);
                let dport = u16::from_be_bytes([chunk[off + 2], chunk[off + 3]]);
                let seq = u32::from_be_bytes([
                    chunk[off + 4],
                    chunk[off + 5],
                    chunk[off + 6],
                    chunk[off + 7],
                ]);
                let ack = u32::from_be_bytes([
                    chunk[off + 8],
                    chunk[off + 9],
                    chunk[off + 10],
                    chunk[off + 11],
                ]);
                let flags = chunk[off + 13];
                print!(" | tcp{label} {sport}->{dport} seq={seq} ack={ack} flags=0x{flags:02x}");
            }
        }
    }
    println!();
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let send_syn = args.iter().any(|a| a == "--syn");
    let udid = args.iter().find(|a| !a.starts_with("--")).cloned();

    let mut dev = UsbMuxDevice::open(udid.as_deref()).await?;
    println!(
        "opened {} max_packet_size={}",
        dev.info.udid, dev.max_packet_size
    );

    let offer = MuxPacket::version(VersionHeader::HOST_OFFER);
    println!(">> version  {:<3} {}", offer.len(), hex(&offer));
    dev.write_all(&offer).await?;

    // Step 1: read the version reply.
    let reply = tokio::time::timeout(Duration::from_secs(2), dev.read_chunk(16_384)).await??;
    println!("<< reply    {:<3} {}", reply.len(), hex(&reply));
    describe(&reply);

    // Step 2: send the USB mux v2 setup packet.
    let setup = MuxPacket::setup();
    println!(">> setup    {:<3} {}", setup.len(), hex(&setup));
    dev.write_all(&setup).await?;

    // Step 3: optionally provoke the device with a SYN.
    if send_syn {
        let syn = TcpHeader {
            source_port: 1,
            dest_port: 62078,
            seq: 0,
            ack: 0,
            flags: tcp_flags::SYN,
            window: 0x200,
            checksum: 0,
            urgent: 0,
        };
        let packet = MuxPacket::tcp(&syn, &[], 1, 0xffff);
        println!(">> syn      {:<3} {}", packet.len(), hex(&packet));
        dev.write_all(&packet).await?;
    }

    // Step 4: drain whatever the device has to say.
    for round in 1..=5 {
        let chunk = match tokio::time::timeout(Duration::from_secs(2), dev.read_chunk(16_384)).await
        {
            Ok(Ok(c)) => c,
            Ok(Err(e)) => {
                println!("read error: {e}");
                break;
            }
            Err(_) => {
                println!("read timeout (round {round})");
                break;
            }
        };
        println!(
            "<< chunk {round}  {:>5} bytes  {}",
            chunk.len(),
            hex(&chunk[..chunk.len().min(96)])
        );
        describe(&chunk);
    }
    Ok(())
}
