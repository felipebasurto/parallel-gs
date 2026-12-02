// SPDX-FileCopyrightText: 2024 Arntzen Software AS
// SPDX-License-Identifier: LGPL-3.0+

#include "gs_interface.hpp"
#include "device.hpp"
#include "context.hpp"
#include "logging.hpp"
#include <cstring>
#include <string>
#include <vector>

using namespace Granite;
using namespace Vulkan;
using namespace ParallelGS;

static void write_image_upload(GSInterface &iface, uint32_t addr, uint32_t fmt,
                               uint32_t width, uint32_t height, const void *data, size_t size)
{
	BITBLTBUFBits bitblt = {};
	bitblt.DPSM = fmt;
	bitblt.SPSM = fmt;
	bitblt.DBP = addr / PGS_BLOCK_ALIGNMENT_BYTES;
	bitblt.DBW = width / 64;
	iface.write_register(RegisterAddr::BITBLTBUF, bitblt);

	TRXPOSBits trxpos = {};
	iface.write_register(RegisterAddr::TRXPOS, trxpos);

	TRXREGBits trxreg = {};
	trxreg.RRW = width;
	trxreg.RRH = height;
	iface.write_register(RegisterAddr::TRXREG, trxreg);

	TRXDIRBits trxdir = {};
	trxdir.XDIR = 0; // HOST-to-LOCAL
	iface.write_register(RegisterAddr::TRXDIR, trxdir);

	if ((size % 16) != 0)
	{
		LOGE("Transfer size is not qword aligned.\n");
		return;
	}

	// GIF NLOOP is a 15-bit count. Feed large uploads in independent IMAGE chunks.
	for (size_t offset = 0; offset < size; )
	{
		size_t chunk = std::min<size_t>(size - offset, 4096 * 16);
		std::vector<uint8_t> stream(sizeof(GIFTagBits) + chunk);
		GIFTagBits tag = {};
		tag.FLG = GIFTagBits::IMAGE;
		tag.EOP = offset + chunk == size ? 1 : 0;
		tag.NLOOP = chunk / 16;
		memcpy(stream.data(), &tag, sizeof(tag));
		memcpy(stream.data() + sizeof(tag), static_cast<const uint8_t *>(data) + offset, chunk);
		iface.gif_transfer(1, stream.data(), stream.size());
		offset += chunk;
	}
}

static void write_local_copy(GSInterface &iface, uint32_t src_addr, uint32_t dst_addr, uint32_t fmt,
                             uint32_t width, uint32_t height)
{
	BITBLTBUFBits bitblt = {};
	bitblt.SPSM = fmt;
	bitblt.DPSM = fmt;
	bitblt.SBP = src_addr / PGS_BLOCK_ALIGNMENT_BYTES;
	bitblt.SBW = width / 64;
	bitblt.DBP = dst_addr / PGS_BLOCK_ALIGNMENT_BYTES;
	bitblt.DBW = width / 64;
	iface.write_register(RegisterAddr::BITBLTBUF, bitblt);

	TRXPOSBits trxpos = {};
	iface.write_register(RegisterAddr::TRXPOS, trxpos);

	TRXREGBits trxreg = {};
	trxreg.RRW = width;
	trxreg.RRH = height;
	iface.write_register(RegisterAddr::TRXREG, trxreg);

	TRXDIRBits trxdir = {};
	trxdir.XDIR = 2; // LOCAL-to-LOCAL; writing TRXDIR starts the copy immediately.
	iface.write_register(RegisterAddr::TRXDIR, trxdir);
}

static bool readback_and_compare(GSInterface &iface, uint32_t addr, uint32_t fmt,
                                 uint32_t width, uint32_t height,
                                 const std::vector<uint8_t> &expected, const char *name)
{
	BITBLTBUFBits bitblt = {};
	bitblt.DPSM = fmt;
	bitblt.SPSM = fmt;
	bitblt.SBP = addr / PGS_BLOCK_ALIGNMENT_BYTES;
	bitblt.SBW = width / 64;
	iface.write_register(RegisterAddr::BITBLTBUF, bitblt);

	TRXPOSBits trxpos = {};
	iface.write_register(RegisterAddr::TRXPOS, trxpos);

	TRXREGBits trxreg = {};
	trxreg.RRW = width;
	trxreg.RRH = height;
	iface.write_register(RegisterAddr::TRXREG, trxreg);

	TRXDIRBits trxdir = {};
	trxdir.XDIR = 1; // LOCAL-to-HOST
	iface.write_register(RegisterAddr::TRXDIR, trxdir);

	std::vector<uint8_t> got(expected.size());
	iface.read_transfer_fifo(got.data(), got.size() / 16);
	if (got != expected)
	{
		size_t first = 0;
		while (first < got.size() && got[first] == expected[first])
			first++;
		LOGE("%s readback mismatch at byte %zu: got 0x%02x expected 0x%02x.\n",
		     name, first, first < got.size() ? got[first] : 0, first < expected.size() ? expected[first] : 0);
		return false;
	}
	LOGI("%s transfer round-trip PASS (%zu bytes).\n", name, expected.size());
	return true;
}

static bool test_transfer_format(GSInterface &iface, uint32_t fmt, const char *name,
                                 uint32_t addr, uint32_t width, uint32_t height, uint32_t bpp)
{
	size_t size = size_t(width) * height * bpp / 8;
	std::vector<uint8_t> data(size);
	for (size_t i = 0; i < size; i++)
		data[i] = uint8_t((i * 37 + width * 3 + fmt * 11) & 0xff);
	write_image_upload(iface, addr, fmt, width, height, data.data(), data.size());
	return readback_and_compare(iface, addr, fmt, width, height, data, name);
}

static constexpr uint32_t SimpleNoTextureTriangles = 300;

static void write_packed_primitive(GSInterface &iface)
{
	constexpr uint32_t num_triangles = SimpleNoTextureTriangles;
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	};
	std::vector<Vertex> vertices(num_triangles * 3);
	for (uint32_t i = 0; i < num_triangles; i++)
	{
		float x = float((i * 7) % 600) + 4.0f;
		float y = float((i * 11) % 400) + 4.0f;
		for (uint32_t j = 0; j < 3; j++)
		{
			auto &v = vertices[i * 3 + j];
			v.rgba.R = 0xff;
			v.rgba.G = 0x80;
			v.rgba.B = 0x20;
			v.rgba.A = 0x80;
			v.xyz.X = int((x + float(j == 1 ? 2 : 0)) * float(1 << PGS_SUBPIXEL_BITS));
			v.xyz.Y = int((y + float(j == 2 ? 2 : 0)) * float(1 << PGS_SUBPIXEL_BITS));
		}
	}

	GIFTagBits tag = {};
	tag.NLOOP = vertices.size();
	tag.EOP = 1;
	tag.PRE = 1;
	tag.PRIM = int(PRIMType::TriangleList);
	tag.FLG = GIFTagBits::PACKED;
	tag.NREG = 2;
	tag.REGS = uint64_t(GIFAddr::RGBAQ) | (uint64_t(GIFAddr::XYZ2) << 4);

	std::vector<uint8_t> stream(sizeof(tag) + vertices.size() * sizeof(Vertex));
	memcpy(stream.data(), &tag, sizeof(tag));
	memcpy(stream.data() + sizeof(tag), vertices.data(), vertices.size() * sizeof(Vertex));
	iface.gif_transfer(1, stream.data(), stream.size());
}

static bool test_qword_clear(GSInterface &iface)
{
	PRMODECONTBits ac = {};
	ac.AC = 1;
	iface.write_register(RegisterAddr::PRMODECONT, ac);

	TESTBits test = {};
	test.ZTE = 0;
	iface.write_register(RegisterAddr::TEST_1, test);

	FRAMEBits frame = {};
	frame.PSM = PSMCT32;
	frame.FBW = 640 / 64;
	iface.write_register(RegisterAddr::FRAME_1, frame);

	ZBUFBits zbuf = {};
	zbuf.ZMSK = 1;
	iface.write_register(RegisterAddr::ZBUF_1, zbuf);

	SCISSORBits scissor = {};
	scissor.SCAX1 = 639;
	scissor.SCAY1 = 447;
	iface.write_register(RegisterAddr::SCISSOR_1, scissor);

	write_packed_primitive(iface);
	iface.flush();
	FlushStats stats = iface.consume_flush_stats();
	LOGI("qword clear dispatches: %u, shading dispatches: %u, simple-family dispatches: %u, "
	     "simple-no-texture passes/primitives: %u/%u.\n",
	     stats.num_qword_clear_dispatches, stats.num_single_sample_dispatches,
	     stats.num_simple_family_dispatches,
	     stats.num_simple_no_texture_passes, stats.num_simple_no_texture_primitives);
	if (stats.num_qword_clear_dispatches == 0 || stats.num_single_sample_dispatches == 0)
	{
		LOGE("qword clear/render dispatch counter test failed.\n");
		return false;
	}
	if (stats.num_simple_family_dispatches == 0 || stats.num_simple_no_texture_passes == 0 ||
	    stats.num_simple_no_texture_primitives != SimpleNoTextureTriangles)
	{
		LOGE("simple-family untextured coverage failed: family_dispatches=%u notex_passes=%u "
		     "notex_primitives=%u expected_primitives=%u.\n",
		     stats.num_simple_family_dispatches, stats.num_simple_no_texture_passes,
		     stats.num_simple_no_texture_primitives, SimpleNoTextureTriangles);
		return false;
	}
	LOGI("qword clear and simple-family untextured dispatch PASS.\n");
	return true;
}

static bool test_local_to_local_copy(GSInterface &iface)
{
	constexpr uint32_t width = 64;
	constexpr uint32_t height = 8;
	constexpr uint32_t src_addr = 0x200000;
	constexpr uint32_t dst_addr = 0x300000;
	constexpr size_t size = size_t(width) * height * 4;
	std::vector<uint8_t> data(size);
	std::vector<uint8_t> dest_sentinel(size);
	for (size_t i = 0; i < size; i++)
	{
		data[i] = uint8_t((i * 29 + (i >> 5) * 3 + 17) & 0xff);
		dest_sentinel[i] = uint8_t(0xa5 ^ (i & 0xff));
	}

	write_image_upload(iface, dst_addr, PSMCT32, width, height, dest_sentinel.data(), dest_sentinel.size());
	write_image_upload(iface, src_addr, PSMCT32, width, height, data.data(), data.size());
	write_local_copy(iface, src_addr, dst_addr, PSMCT32, width, height);
	return readback_and_compare(iface, dst_addr, PSMCT32, width, height, data, "local-to-local-psmct32");
}

static bool test_large_readback_4mib(GSInterface &iface, bool prefer_device_local)
{
	constexpr uint32_t width = 1024;
	constexpr uint32_t height = 1024;
	constexpr size_t size = size_t(width) * height * 4;
	std::vector<uint8_t> data(size);
	for (size_t i = 0; i < size; i++)
		data[i] = uint8_t((i * 13 + (i >> 8) * 7 + 3) & 0xff);
	write_image_upload(iface, 0, PSMCT32, width, height, data.data(), data.size());
	bool ok = readback_and_compare(iface, 0, PSMCT32, width, height, data, "large-4mib");
	if (ok)
		LOGI("large 4 MiB upload/readback PASS (%s).\n", prefer_device_local ? "device-local preferred" : "UMA");
	return ok;
}

int main(int argc, char **argv)
{
	bool prefer_device_local = false;
	for (int i = 1; i < argc; i++)
	{
		if (std::string(argv[i]) == "--prefer-device-local-vram")
			prefer_device_local = true;
		else if (std::string(argv[i]) == "--help")
		{
			LOGI("Usage: parallel-gs-transfer-test [--prefer-device-local-vram]\n");
			return EXIT_SUCCESS;
		}
	}

	if (!Context::init_loader(nullptr))
		return EXIT_FAILURE;
	Context ctx;
	ctx.set_num_thread_indices(1);
	if (!ctx.init_instance_and_device(nullptr, 0, nullptr, 0,
	                                  CONTEXT_CREATION_ENABLE_PUSH_DESCRIPTOR_BIT |
	                                  CONTEXT_CREATION_ENABLE_DESCRIPTOR_HEAP_BIT |
	                                  CONTEXT_CREATION_ENABLE_DESCRIPTOR_BUFFER_BIT))
		return EXIT_FAILURE;

	Device device;
	device.set_context(ctx);
	device.init_frame_contexts(4);

	GSInterface iface;
	GSOptions opts = {};
	opts.super_sampling = SuperSampling::X1;
	opts.prefer_device_local_vram = prefer_device_local;
	if (!iface.init(&device, opts))
		return EXIT_FAILURE;

	DebugMode debug = {};
	debug.deterministic_timeline_query = true;
	iface.set_debug_mode(debug);

	bool ok = true;
	ok = test_qword_clear(iface) && ok;
	ok = test_transfer_format(iface, PSMCT32, "PSMCT32", 0x100000, 64, 8, 32) && ok;
	ok = test_transfer_format(iface, PSMCT16, "PSMCT16", 0x140000, 64, 8, 16) && ok;
	ok = test_transfer_format(iface, PSMT8, "PSMT8", 0x180000, 64, 8, 8) && ok;
	ok = test_local_to_local_copy(iface) && ok;
	ok = test_large_readback_4mib(iface, prefer_device_local) && ok;

	if (!ok)
		return EXIT_FAILURE;
	LOGI("parallel-gs-transfer-test PASS (%s).\n", prefer_device_local ? "device-local" : "UMA");
	return EXIT_SUCCESS;
}
