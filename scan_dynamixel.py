#!/usr/bin/env python3
"""Scan the Dynamixel bus for any responding servo across common baudrates."""

from dynamixel_sdk import PortHandler, PacketHandler, COMM_SUCCESS

PORT = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTAAMLV4-if00-port0"
BAUDRATES = [4000000, 2000000, 1000000, 57600, 115200]
ID_RANGE = range(0, 20)

ph = PortHandler(PORT)
pk = PacketHandler(2.0)

if not ph.openPort():
    raise SystemExit(f"Cannot open {PORT}")

for baud in BAUDRATES:
    if not ph.setBaudRate(baud):
        print(f"[{baud}] could not set baudrate")
        continue
    found = []
    for dxl_id in ID_RANGE:
        model, result, error = pk.ping(ph, dxl_id)
        if result == COMM_SUCCESS:
            found.append((dxl_id, model))
    print(f"[{baud:>7} baud] found: {found if found else 'none'}")

ph.closePort()
