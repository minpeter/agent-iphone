/* Safe, thin libusb-1.0 C-ABI bridge for agent-iphone Blood Layer 0 (`agent_iphone_mux`).
 *
 * Invariants:
 * 1. Read-only enumeration (`aiph_usb_list_apple_devices`) NEVER claims interfaces,
 *    NEVER switches USB configurations, and NEVER detaches kernel drivers.
 * 2. Protected Apple host/bridge devices (`05ac:8600` Intel T1/T2 bridge and
 *    `05ac:1905` Apple Silicon Mac) are unconditionally excluded from enumeration,
 *    open, claim, and bulk I/O.
 * 3. Outbound bulk writes whose length is an exact non-zero multiple of
 *    `wMaxPacketSize` are split into `(len - 1, 1)` to avoid standalone ZLPs
 *    (which WSL2/`usbipd-win` VHCI drops, stalling iOS 27).
 */
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libusb-1.0/libusb.h>

#define AIPH_VID_APPLE 0x05ACu
#define AIPH_PID_RANGE_LOW 0x1290u
#define AIPH_PID_RANGE_HIGH 0x12BFu
#define AIPH_PID_AS_RESTORE_LOW 0x1901u
#define AIPH_PID_AS_RESTORE_HIGH 0x1904u
#define AIPH_PID_AS_BRIDGE 0x1905u
#define AIPH_PID_T2_BRIDGE 0x8600u

#define AIPH_MUX_CLASS 255u
#define AIPH_MUX_SUBCLASS 254u
#define AIPH_MUX_PROTOCOL 2u

static int is_protected_apple_bridge_c(uint16_t vid, uint16_t pid) {
    return vid == AIPH_VID_APPLE && (pid == AIPH_PID_T2_BRIDGE || pid == AIPH_PID_AS_BRIDGE);
}

static int is_mux_capable_product_c(uint16_t pid) {
    if (is_protected_apple_bridge_c(AIPH_VID_APPLE, pid)) {
        return 0;
    }
    return (pid >= AIPH_PID_RANGE_LOW && pid <= AIPH_PID_RANGE_HIGH) ||
           (pid >= AIPH_PID_AS_RESTORE_LOW && pid <= AIPH_PID_AS_RESTORE_HIGH);
}

/* Format one CSV-like line per attached mux-capable Apple USB device:
 *   `<bus>,<addr>,<vid_hex>,<pid_hex>,<serial>\n`
 * Strictly read-only: only opens handle briefly to read string descriptor if readable;
 * falls back to empty serial on EACCES without failing enumeration.
 * Returns number of bytes written (excluding NUL) or negative libusb error code.
 */
int32_t aiph_usb_list_apple_devices(uint8_t *out_buf, size_t out_cap, size_t *written_out) {
    if (written_out == NULL || (out_cap > 0 && out_buf == NULL)) {
        return -1;
    }
    *written_out = 0;

    libusb_context *ctx = NULL;
    int rc = libusb_init(&ctx);
    if (rc != 0 || ctx == NULL) {
        return rc != 0 ? rc : -2;
    }

    libusb_device **list = NULL;
    ssize_t cnt = libusb_get_device_list(ctx, &list);
    if (cnt < 0) {
        libusb_exit(ctx);
        return (int32_t)cnt;
    }

    size_t pos = 0;
    for (ssize_t i = 0; i < cnt; i++) {
        libusb_device *dev = list[i];
        struct libusb_device_descriptor desc;
        if (libusb_get_device_descriptor(dev, &desc) != 0) {
            continue;
        }
        if (desc.idVendor != AIPH_VID_APPLE ||
            is_protected_apple_bridge_c(desc.idVendor, desc.idProduct) ||
            !is_mux_capable_product_c(desc.idProduct)) {
            continue;
        }

        uint8_t bus = libusb_get_bus_number(dev);
        uint8_t addr = libusb_get_device_address(dev);
        char serial[128];
        serial[0] = '\0';

        if (desc.iSerialNumber != 0) {
            libusb_device_handle *h = NULL;
            if (libusb_open(dev, &h) == 0 && h != NULL) {
                unsigned char tmp[128];
                int slen = libusb_get_string_descriptor_ascii(h, desc.iSerialNumber, tmp, (int)(sizeof(tmp) - 1));
                if (slen > 0) {
                    size_t n = (size_t)slen;
                    if (n >= sizeof(serial)) {
                        n = sizeof(serial) - 1;
                    }
                    size_t k = 0;
                    for (size_t j = 0; j < n; j++) {
                        unsigned char ch = tmp[j];
                        if (ch >= 0x20 && ch <= 0x7E && ch != ',' && ch != '\n' && ch != '\r') {
                            serial[k++] = (char)ch;
                        }
                    }
                    serial[k] = '\0';
                }
                libusb_close(h);
            }
        }

        char line[256];
        int n = snprintf(
            line,
            sizeof(line),
            "%u,%u,%04x,%04x,%s\n",
            (unsigned)bus,
            (unsigned)addr,
            (unsigned)desc.idVendor,
            (unsigned)desc.idProduct,
            serial
        );
        if (n > 0 && (size_t)n <= out_cap - pos) {
            memcpy(out_buf + pos, line, (size_t)n);
            pos += (size_t)n;
        }
    }

    libusb_free_device_list(list, 1);
    libusb_exit(ctx);
    *written_out = pos;
    return 0;
}

typedef struct aiph_usb_handle {
    libusb_context *ctx;
    libusb_device_handle *dev;
    int interface_number;
    uint8_t ep_in;
    uint8_t ep_out;
    uint16_t max_packet_size;
} aiph_usb_handle_t;

static int find_mux_endpoints_in_config(
    const struct libusb_config_descriptor *cfg,
    int *ifnum_out,
    uint8_t *ep_in_out,
    uint8_t *ep_out_out,
    uint16_t *max_pkt_out
) {
    if (cfg == NULL) {
        return 0;
    }
    for (uint8_t i = 0; i < cfg->bNumInterfaces; i++) {
        const struct libusb_interface *intf = &cfg->interface[i];
        for (int a = 0; a < intf->num_altsetting; a++) {
            const struct libusb_interface_descriptor *alt = &intf->altsetting[a];
            if (alt->bInterfaceClass == AIPH_MUX_CLASS &&
                alt->bInterfaceSubClass == AIPH_MUX_SUBCLASS &&
                alt->bInterfaceProtocol == AIPH_MUX_PROTOCOL &&
                alt->bNumEndpoints == 2) {
                uint8_t ep_in = 0;
                uint8_t ep_out = 0;
                uint16_t max_pkt = 512;
                for (uint8_t e = 0; e < alt->bNumEndpoints; e++) {
                    const struct libusb_endpoint_descriptor *ep = &alt->endpoint[e];
                    if ((ep->bmAttributes & LIBUSB_TRANSFER_TYPE_MASK) != LIBUSB_TRANSFER_TYPE_BULK) {
                        continue;
                    }
                    if ((ep->bEndpointAddress & LIBUSB_ENDPOINT_DIR_MASK) == LIBUSB_ENDPOINT_IN) {
                        ep_in = ep->bEndpointAddress;
                    } else {
                        ep_out = ep->bEndpointAddress;
                        if (ep->wMaxPacketSize > 0) {
                            max_pkt = (uint16_t)(ep->wMaxPacketSize & 0x07FFu);
                        }
                    }
                }
                if (ep_in != 0 && ep_out != 0) {
                    *ifnum_out = (int)alt->bInterfaceNumber;
                    *ep_in_out = ep_in;
                    *ep_out_out = ep_out;
                    *max_pkt_out = max_pkt;
                    return 1;
                }
            }
        }
    }
    return 0;
}

/* Open the Apple mux interface on the device at (bus, addr).
 * Selects the highest-value configuration exposing class 255/254/2 bulk endpoints.
 * Returns NULL on error (or if protected bridge / no permission / interface busy).
 */
void *aiph_usb_open_mux(uint8_t bus, uint8_t addr) {
    libusb_context *ctx = NULL;
    if (libusb_init(&ctx) != 0 || ctx == NULL) {
        return NULL;
    }

    libusb_device **list = NULL;
    ssize_t cnt = libusb_get_device_list(ctx, &list);
    if (cnt < 0) {
        libusb_exit(ctx);
        return NULL;
    }

    libusb_device *target = NULL;
    struct libusb_device_descriptor desc;
    memset(&desc, 0, sizeof(desc));

    for (ssize_t i = 0; i < cnt; i++) {
        libusb_device *dev = list[i];
        if (libusb_get_bus_number(dev) == bus && libusb_get_device_address(dev) == addr) {
            if (libusb_get_device_descriptor(dev, &desc) == 0 &&
                desc.idVendor == AIPH_VID_APPLE &&
                !is_protected_apple_bridge_c(desc.idVendor, desc.idProduct) &&
                is_mux_capable_product_c(desc.idProduct)) {
                target = dev;
                break;
            }
        }
    }

    if (target == NULL) {
        libusb_free_device_list(list, 1);
        libusb_exit(ctx);
        return NULL;
    }

    /* Search configurations from highest bConfigurationValue down. */
    int best_cfg_val = -1;
    int best_ifnum = -1;
    uint8_t best_ep_in = 0;
    uint8_t best_ep_out = 0;
    uint16_t best_max_pkt = 512;

    for (uint8_t c = 0; c < desc.bNumConfigurations; c++) {
        struct libusb_config_descriptor *cfg = NULL;
        if (libusb_get_config_descriptor(target, c, &cfg) != 0 || cfg == NULL) {
            continue;
        }
        int ifnum = -1;
        uint8_t ep_in = 0, ep_out = 0;
        uint16_t max_pkt = 512;
        if (find_mux_endpoints_in_config(cfg, &ifnum, &ep_in, &ep_out, &max_pkt)) {
            if ((int)cfg->bConfigurationValue > best_cfg_val) {
                best_cfg_val = (int)cfg->bConfigurationValue;
                best_ifnum = ifnum;
                best_ep_in = ep_in;
                best_ep_out = ep_out;
                best_max_pkt = max_pkt;
            }
        }
        libusb_free_config_descriptor(cfg);
    }

    if (best_cfg_val < 0 || best_ifnum < 0) {
        libusb_free_device_list(list, 1);
        libusb_exit(ctx);
        return NULL;
    }

    libusb_device_handle *dh = NULL;
    if (libusb_open(target, &dh) != 0 || dh == NULL) {
        libusb_free_device_list(list, 1);
        libusb_exit(ctx);
        return NULL;
    }
    libusb_free_device_list(list, 1);

    int active_cfg = 0;
    if (libusb_get_configuration(dh, &active_cfg) == 0 && active_cfg != best_cfg_val) {
        (void)libusb_set_configuration(dh, best_cfg_val);
    }

    if (libusb_claim_interface(dh, best_ifnum) != 0) {
        libusb_close(dh);
        libusb_exit(ctx);
        return NULL;
    }

    aiph_usb_handle_t *h = (aiph_usb_handle_t *)calloc(1, sizeof(aiph_usb_handle_t));
    if (h == NULL) {
        libusb_release_interface(dh, best_ifnum);
        libusb_close(dh);
        libusb_exit(ctx);
        return NULL;
    }
    h->ctx = ctx;
    h->dev = dh;
    h->interface_number = best_ifnum;
    h->ep_in = best_ep_in;
    h->ep_out = best_ep_out;
    h->max_packet_size = best_max_pkt;
    return (void *)h;
}

uint16_t aiph_usb_max_packet_size(void *handle_ptr) {
    if (handle_ptr == NULL) {
        return 0;
    }
    return ((aiph_usb_handle_t *)handle_ptr)->max_packet_size;
}

/* Bulk OUT write with ZLP-avoiding (len - 1, 1) split on exact wMaxPacketSize multiples. */
int32_t aiph_usb_bulk_write(
    void *handle_ptr,
    const uint8_t *data,
    size_t len,
    uint32_t timeout_ms
) {
    if (handle_ptr == NULL || (len > 0 && data == NULL)) {
        return -1;
    }
    if (len == 0) {
        return 0;
    }
    aiph_usb_handle_t *h = (aiph_usb_handle_t *)handle_ptr;
    unsigned int tmo = timeout_ms == 0 ? 5000u : (unsigned int)timeout_ms;

    size_t first_len = len;
    size_t second_len = 0;
    if (h->max_packet_size > 1 && len > 1 && (len % h->max_packet_size) == 0) {
        first_len = len - 1;
        second_len = 1;
    }

    int transferred = 0;
    int rc = libusb_bulk_transfer(
        h->dev,
        h->ep_out,
        (unsigned char *)data,
        (int)first_len,
        &transferred,
        tmo
    );
    if (rc != 0 || (size_t)transferred != first_len) {
        return rc != 0 ? rc : -5;
    }

    if (second_len > 0) {
        transferred = 0;
        rc = libusb_bulk_transfer(
            h->dev,
            h->ep_out,
            (unsigned char *)(data + first_len),
            (int)second_len,
            &transferred,
            tmo
        );
        if (rc != 0 || (size_t)transferred != second_len) {
            return rc != 0 ? rc : -5;
        }
    }
    return 0;
}

int32_t aiph_usb_bulk_read(
    void *handle_ptr,
    uint8_t *out_buf,
    size_t out_cap,
    uint32_t timeout_ms,
    size_t *actual_out
) {
    if (handle_ptr == NULL || out_buf == NULL || out_cap == 0 || actual_out == NULL) {
        return -1;
    }
    aiph_usb_handle_t *h = (aiph_usb_handle_t *)handle_ptr;
    unsigned int tmo = timeout_ms == 0 ? 5000u : (unsigned int)timeout_ms;
    int transferred = 0;
    int rc = libusb_bulk_transfer(
        h->dev,
        h->ep_in,
        (unsigned char *)out_buf,
        (int)out_cap,
        &transferred,
        tmo
    );
    if (rc != 0) {
        *actual_out = 0;
        return rc;
    }
    *actual_out = transferred > 0 ? (size_t)transferred : 0;
    return 0;
}

void aiph_usb_close(void *handle_ptr) {
    if (handle_ptr == NULL) {
        return;
    }
    aiph_usb_handle_t *h = (aiph_usb_handle_t *)handle_ptr;
    if (h->dev != NULL) {
        libusb_release_interface(h->dev, h->interface_number);
        libusb_close(h->dev);
    }
    if (h->ctx != NULL) {
        libusb_exit(h->ctx);
    }
    free(h);
}
