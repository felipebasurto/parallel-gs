// SPDX-FileCopyrightText: 2024 Arntzen Software AS
// SPDX-FileContributor: Hans-Kristian Arntzen
// SPDX-FileContributor: Runar Heyer
// SPDX-License-Identifier: LGPL-3.0+

#include "gs_renderer.hpp"
#include "device.hpp"
#include "context.hpp"
#include "gs_dump_parser.hpp"
#include "gs_interface.hpp"
#include "gs_dump_generator.hpp"
#include <stdlib.h>

using namespace Vulkan;
using namespace ParallelGS;

static void write_clear_quad(GSDumpGenerator &iface, int x0, int y0, int x1, int y1)
{
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[2] = {};

	vertices[0].xyz.X = x0 << PGS_SUBPIXEL_BITS;
	vertices[0].xyz.Y = y0 << PGS_SUBPIXEL_BITS;
	vertices[1].xyz.X = x1 << PGS_SUBPIXEL_BITS;
	vertices[1].xyz.Y = y1 << PGS_SUBPIXEL_BITS;

	vertices[0].rgba.R = 0x00;
	vertices[0].rgba.G = 0x00;
	vertices[0].rgba.B = 0xff;
	vertices[0].rgba.A = 0x00;
	vertices[1].rgba.R = 0x00;
	vertices[1].rgba.G = 0x00;
	vertices[1].rgba.B = 0xff;
	vertices[1].rgba.A = 0x00;

	PRIMBits prim = {};
	prim.PRIM = 6; // Sprite

	static const GIFAddr addr[] = { GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 2, vertices);
}

static void write_line_primitive(GSDumpGenerator &iface, float x0, float y0, float x1, float y1)
{
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[2] = {};

	for (auto &v : vertices)
	{
		v.rgba.R = 0xff;
		v.rgba.G = 0xff;
		v.rgba.B = 0xff;
		v.rgba.A = 0x80;
	}

	vertices[0].xyz.X = int(x0 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[0].xyz.Y = int(y0 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[1].xyz.X = int(x1 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[1].xyz.Y = int(y1 * float(1 << PGS_SUBPIXEL_BITS));

	PRIMBits prim = {};
	prim.PRIM = int(PRIMType::LineList);
	prim.AA1 = 1;

	static const GIFAddr addr[] = { GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 2, vertices);
}

static void write_tri_primitive(
		GSDumpGenerator &iface,
		float x0, float y0, float x1, float y1, float x2, float y2)
{
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[3] = {};

	for (auto &v : vertices)
	{
		v.rgba.R = 0xff;
		v.rgba.G = 0xff;
		v.rgba.B = 0xff;
		v.rgba.A = 0x80;
	}

	vertices[0].xyz.X = int(x0 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[0].xyz.Y = int(y0 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[1].xyz.X = int(x1 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[1].xyz.Y = int(y1 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[2].xyz.X = int(x2 * float(1 << PGS_SUBPIXEL_BITS));
	vertices[2].xyz.Y = int(y2 * float(1 << PGS_SUBPIXEL_BITS));

	PRIMBits prim = {};
	prim.PRIM = int(PRIMType::TriangleList);
	prim.AA1 = 1;

	static const GIFAddr addr[] = { GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 3, vertices);
}

// Triangle strip: the vertex kick reuses the last two vertices, exercising a different
// drawing-kick path than loose triangles. Five vertices -> three triangles.
static void write_tri_strip_primitive(GSDumpGenerator &iface, float base_x, float base_y)
{
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[5] = {};

	for (auto &v : vertices)
	{
		v.rgba.R = 0x80;
		v.rgba.G = 0xff;
		v.rgba.B = 0x40;
		v.rgba.A = 0x80;
	}

	static const float dx[5] = { 0.0f, 0.0f, 3.0f, 3.0f, 6.0f };
	static const float dy[5] = { 0.0f, 2.0f, 0.0f, 2.0f, 0.0f };
	for (int i = 0; i < 5; i++)
	{
		vertices[i].xyz.X = int((base_x + dx[i]) * float(1 << PGS_SUBPIXEL_BITS));
		vertices[i].xyz.Y = int((base_y + dy[i]) * float(1 << PGS_SUBPIXEL_BITS));
	}

	PRIMBits prim = {};
	prim.PRIM = int(PRIMType::TriangleStrip);

	static const GIFAddr addr[] = { GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 5, vertices);
}

// Triangle fan: the kick reuses the first vertex. Five vertices -> three triangles.
static void write_tri_fan_primitive(GSDumpGenerator &iface, float base_x, float base_y)
{
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[5] = {};

	for (auto &v : vertices)
	{
		v.rgba.R = 0xff;
		v.rgba.G = 0x60;
		v.rgba.B = 0x80;
		v.rgba.A = 0x80;
	}

	static const float dx[5] = { 0.0f, 2.0f, 3.0f, 2.0f, 0.0f };
	static const float dy[5] = { 0.0f, -1.0f, 1.0f, 3.0f, 3.0f };
	for (int i = 0; i < 5; i++)
	{
		vertices[i].xyz.X = int((base_x + dx[i]) * float(1 << PGS_SUBPIXEL_BITS));
		vertices[i].xyz.Y = int((base_y + dy[i]) * float(1 << PGS_SUBPIXEL_BITS));
	}

	PRIMBits prim = {};
	prim.PRIM = int(PRIMType::TriangleFan);

	static const GIFAddr addr[] = { GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 5, vertices);
}

// Line strip: connected segments, three vertices -> two lines.
static void write_line_strip_primitive(GSDumpGenerator &iface, float base_x, float base_y)
{
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[3] = {};

	for (auto &v : vertices)
	{
		v.rgba.R = 0xff;
		v.rgba.G = 0xff;
		v.rgba.B = 0x00;
		v.rgba.A = 0x80;
	}

	static const float dx[3] = { 0.0f, 4.0f, 8.0f };
	static const float dy[3] = { 0.0f, 3.0f, 0.5f };
	for (int i = 0; i < 3; i++)
	{
		vertices[i].xyz.X = int((base_x + dx[i]) * float(1 << PGS_SUBPIXEL_BITS));
		vertices[i].xyz.Y = int((base_y + dy[i]) * float(1 << PGS_SUBPIXEL_BITS));
	}

	PRIMBits prim = {};
	prim.PRIM = int(PRIMType::LineStrip);
	prim.AA1 = 1;

	static const GIFAddr addr[] = { GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 3, vertices);
}

// Point list: one vertex per primitive.
static void write_point_primitive(GSDumpGenerator &iface, float base_x, float base_y)
{
	struct Vertex
	{
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[4] = {};

	for (int i = 0; i < 4; i++)
	{
		vertices[i].rgba.R = 0x00;
		vertices[i].rgba.G = 0xff;
		vertices[i].rgba.B = 0xff;
		vertices[i].rgba.A = 0xff;
		vertices[i].xyz.X = int((base_x + float(i) * 2.5f) * float(1 << PGS_SUBPIXEL_BITS));
		vertices[i].xyz.Y = int((base_y + float(i % 2) * 2.0f) * float(1 << PGS_SUBPIXEL_BITS));
	}

	PRIMBits prim = {};
	prim.PRIM = int(PRIMType::Point);

	static const GIFAddr addr[] = { GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 4, vertices);
}

// Perspective-correct textured triangle (STQ coordinates, FST=0): a different shader path
// from the FST=1 UV sprites above, and the common case in real games.
static void write_stq_tri_primitive(GSDumpGenerator &iface, float base_x, float base_y)
{
	struct Vertex
	{
		PackedSTBits stq;
		PackedRGBAQBits rgba;
		PackedXYZBits xyz;
	} vertices[3] = {};

	for (auto &v : vertices)
	{
		v.stq.S = 0.0f;
		v.stq.T = 0.0f;
		v.stq.Q = 1.0f;
		v.rgba.R = 0xff;
		v.rgba.G = 0xff;
		v.rgba.B = 0xff;
		v.rgba.A = 0x80;
	}
	vertices[1].stq.S = 1.0f;
	vertices[2].stq.T = 1.0f;

	static const float dx[3] = { 0.0f, 12.0f, 0.0f };
	static const float dy[3] = { 0.0f, 0.0f, 10.0f };
	for (int i = 0; i < 3; i++)
	{
		vertices[i].xyz.X = int((base_x + dx[i]) * float(1 << PGS_SUBPIXEL_BITS));
		vertices[i].xyz.Y = int((base_y + dy[i]) * float(1 << PGS_SUBPIXEL_BITS));
	}

	PRIMBits prim = {};
	prim.PRIM = int(PRIMType::TriangleList);
	prim.TME = 1;
	prim.FST = 0; // STQ perspective-correct
	prim.ABE = 0;

	static const GIFAddr addr[] = { GIFAddr::ST, GIFAddr::RGBAQ, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 3, 3, vertices);
}

static void write_sprite_primitive(GSDumpGenerator &iface, int x0, int y0, int x1, int y1)
{
	struct Vertex
	{
		PackedUVBits uv;
		PackedXYZBits xyz;
	} vertices[2] = {};

	vertices[0].xyz.X = x0 << PGS_SUBPIXEL_BITS;
	vertices[0].xyz.Y = y0 << PGS_SUBPIXEL_BITS;
	vertices[1].xyz.X = x1 << PGS_SUBPIXEL_BITS;
	vertices[1].xyz.Y = y1 << PGS_SUBPIXEL_BITS;

	vertices[0].uv.U = 0;
	vertices[0].uv.V = 0;
	vertices[1].uv.U = 16 << PGS_SUBPIXEL_BITS;
	vertices[1].uv.V = 16 << PGS_SUBPIXEL_BITS;

	PRIMBits prim = {};
	prim.TME = 1;
	prim.FST = 1;
	prim.ABE = 1;
	prim.PRIM = 6; // Sprite

	static const GIFAddr addr[] = { GIFAddr::UV, GIFAddr::XYZ2 };
	iface.write_packed(prim, addr, 2, 2, vertices);
}

static void write_local_copy(GSDumpGenerator &iface,
                             uint32_t src_x, uint32_t src_y,
                             uint32_t dst_x, uint32_t dst_y,
                             uint32_t width, uint32_t height,
                             uint32_t buffer_width)
{
	BITBLTBUFBits bitblt = {};
	bitblt.SPSM = PSMCT32;
	bitblt.DPSM = PSMCT32;
	bitblt.SBP = 0;
	bitblt.DBP = 0;
	bitblt.SBW = buffer_width / 64;
	bitblt.DBW = buffer_width / 64;
	iface.write_register(RegisterAddr::BITBLTBUF, bitblt);

	TRXPOSBits trxpos = {};
	trxpos.SSAX = src_x;
	trxpos.SSAY = src_y;
	trxpos.DSAX = dst_x;
	trxpos.DSAY = dst_y;
	iface.write_register(RegisterAddr::TRXPOS, trxpos);

	TRXREGBits trxreg = {};
	trxreg.RRW = width;
	trxreg.RRH = height;
	iface.write_register(RegisterAddr::TRXREG, trxreg);

	TRXDIRBits trxdir = {};
	trxdir.XDIR = 2; // LOCAL-to-LOCAL
	iface.write_register(RegisterAddr::TRXDIR, trxdir);
}

static void setup_frame_buffer(GSDumpGenerator &iface)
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
	scissor.SCAX0 = 0;
	scissor.SCAY0 = 0;
	scissor.SCAX1 = 640 - 1;
	scissor.SCAY1 = 448 - 1;
	iface.write_register(RegisterAddr::SCISSOR_1, scissor);
}

static constexpr uint32_t PALETTE_ADDR = 3 * 1024 * 1024;
static constexpr uint32_t TEXTURE_ADDR = 2 * 1024 * 1024;

static void upload_palettes(GSDumpGenerator &iface)
{
	uint32_t lut[256];
	for (int i = 0; i < 256; i++)
		lut[i] = 0x010101 * i + (0x80u << 24);

	iface.write_image_upload(PALETTE_ADDR,
	                         PSMCT32, 16, 16, lut, sizeof(lut));
}

static void run_test(GSDumpGenerator &iface)
{
	setup_frame_buffer(iface);
	upload_palettes(iface);

	uint8_t texture[256];
	for (int i = 0; i < 256; i++)
		texture[i] = uint8_t(i);

	iface.write_image_upload(TEXTURE_ADDR, PSMT8, 16, 16, texture, sizeof(texture));
	iface.write_register(RegisterAddr::TEXFLUSH, uint64_t(0));

	TEX0Bits tex0 = {};
	tex0.TBW = 16 / 64;
	tex0.TW = 4;
	tex0.TH = 4;
	tex0.TCC = 1;
	tex0.TFX = COMBINER_DECAL;
	tex0.TBP0 = TEXTURE_ADDR / PGS_BLOCK_ALIGNMENT_BYTES;
	tex0.PSM = PSMT8;
	tex0.CPSM = PSMCT32;
	tex0.CSM = 0;
	tex0.CLD = 1;
	tex0.CBP = PALETTE_ADDR / PGS_BLOCK_ALIGNMENT_BYTES;
	tex0.CSA = 0;
	iface.write_register(RegisterAddr::TEX0_1, tex0);

	tex0.PSM = PSMT8;
	tex0.CSA = 0;
	tex0.CLD = 0;
	iface.write_register(RegisterAddr::TEX0_1, tex0);

	TEXABits texa = {};
	texa.TA0 = 0x80;
	texa.TA1 = 0x80;
	iface.write_register(RegisterAddr::TEXA, texa);

	ALPHABits alpha = {};
	alpha.A = BLEND_RGB_SOURCE;
	alpha.B = BLEND_RGB_ZERO;
	alpha.C = BLEND_ALPHA_SOURCE;
	alpha.D = BLEND_RGB_ZERO;
	iface.write_register(RegisterAddr::ALPHA_1, alpha);

	write_clear_quad(iface, 0, 0, 32, 32);
	write_sprite_primitive(iface, 0, 0, 16, 16);
	write_line_primitive(iface, 4.2f, 2.0f, 5.4f, 10.0f);
	write_tri_primitive(iface, 4.0f, 4.625f, 4.0f, 4.875f, 19.875f, 4.625f);

	// Textura ancha (1024 px): fuerza el opt-in de sampler feedback en la cache de texturas.
	static constexpr uint32_t BIG_TEXTURE_ADDR = 2 * 1024 * 1024 + 32 * 1024;
	static uint8_t big_texture[1024 * 16];
	for (int i = 0; i < 1024 * 16; i++)
		big_texture[i] = uint8_t(i * 7 + 3);

	iface.write_image_upload(BIG_TEXTURE_ADDR, PSMT8, 1024, 16, big_texture, sizeof(big_texture));
	iface.write_register(RegisterAddr::TEXFLUSH, uint64_t(0));

	TEX0Bits big_tex0 = {};
	big_tex0.TBW = 1024 / 64;
	big_tex0.TW = 10;
	big_tex0.TH = 4;
	big_tex0.TCC = 1;
	big_tex0.TFX = COMBINER_DECAL;
	big_tex0.TBP0 = BIG_TEXTURE_ADDR / PGS_BLOCK_ALIGNMENT_BYTES;
	big_tex0.PSM = PSMT8;
	big_tex0.CPSM = PSMCT32;
	big_tex0.CSM = 0;
	big_tex0.CLD = 1;
	big_tex0.CBP = PALETTE_ADDR / PGS_BLOCK_ALIGNMENT_BYTES;
	big_tex0.CSA = 0;
	iface.write_register(RegisterAddr::TEX0_1, big_tex0);

	write_sprite_primitive(iface, 40, 40, 200, 120);
	write_sprite_primitive(iface, 100, 150, 400, 300);

	// Cobertura de kicks y caminos de shader: strips, fans, lineas conectadas, puntos y
	// textura perspectiva STQ. Zona libre del framebuffer (y > 320).
	write_tri_strip_primitive(iface, 20.0f, 330.0f);
	write_tri_fan_primitive(iface, 80.0f, 340.0f);
	write_line_strip_primitive(iface, 140.0f, 335.0f);
	write_point_primitive(iface, 200.0f, 340.0f);
	write_stq_tri_primitive(iface, 260.0f, 330.0f);

	// Optional stress case for the hierarchical binner. Enough small ordered primitives
	// cross enough tiles to exercise multi-block compaction without changing the default corpus.
	if (getenv("PGS_TEST_MANY_PRIMITIVES"))
	{
		for (int n = 0; n < 768; n++)
		{
			float x = float((n * 37) % 600) + 4.0f;
			float y = float((n * 53) % 400) + 4.0f;
			write_tri_primitive(iface, x, y, x + 3.0f, y + 1.0f, x + 1.0f, y + 4.0f);
		}
	}

	// Transfers which overlap the displayed frame after drawing has happened. The texture
	// uploads above only cover cache memory outside the framebuffer; these two exercise
	// HOST-to-LOCAL and LOCAL-to-LOCAL damage/invalidation ordering in the render target itself.
	if (!getenv("PGS_TEST_DISABLE_TRANSFERS"))
	{
		static uint32_t fb_upload[64 * 8];
		for (uint32_t i = 0; i < 64 * 8; i++)
			fb_upload[i] = 0xff000000u | ((i * 13u) & 0xffu) << 16 | ((i * 7u) & 0xffu) << 8 | (i & 0xffu);
		iface.write_image_upload(0, PSMCT32, 64, 8, fb_upload, sizeof(fb_upload));
		write_local_copy(iface, 0, 0, 32, 8, 32, 8, 640);
	}
}

int main()
{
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
	if (!iface.init(&device, opts))
		return EXIT_FAILURE;

	DebugMode debug_mode;
	debug_mode.feedback_render_target = true;
	iface.set_debug_mode(debug_mode);

	bool use_rdoc = Device::init_renderdoc_capture();
	if (use_rdoc)
		device.begin_renderdoc_capture();

	{
		GSDumpGenerator dump;
		if (!dump.init("/tmp/test.gs", 4 * 1024 * 1024, iface))
			return EXIT_FAILURE;

		run_test(dump);

		auto &priv = iface.get_priv_register_state();

		priv.pmode.EN1 = 1;
		priv.pmode.EN2 = 0;
		priv.pmode.CRTMD = 1;
		priv.pmode.MMOD = 1;
		priv.smode1.CMOD = 2;
		priv.smode1.LC = 32;
		priv.bgcolor.R = 0x30;
		priv.bgcolor.G = 0x40;
		priv.bgcolor.B = 0x50;
		priv.pmode.SLBG = 1;
		priv.pmode.ALP = 0xff;
		priv.smode2.INT = 1;

		priv.dispfb1.FBP = 0;
		priv.dispfb1.FBW = 640 / 64;
		priv.dispfb1.PSM = PSMCT32;
		priv.dispfb1.DBX = 0;
		priv.dispfb1.DBY = 0;
		priv.display1.DX = 640;
		priv.display1.DY = 50;
		priv.display1.MAGH = 3;
		priv.display1.MAGV = 0;
		priv.display1.DW = 32 * 4 - 1;
		priv.display1.DH = 32 - 1;

		dump.write_vsync(0, iface);

		// Optional EXTWRITE experiment. It is opt-in because this synthetic configuration
		// currently crashes llvmpipe in X1 and needs independent investigation before it
		// can join the default regression corpus.
		if (getenv("PGS_TEST_ENABLE_EXTWRITE"))
		{
			priv.extbuf.EXBP = (1024 * 1024) / PGS_BLOCK_ALIGNMENT_BYTES;
			priv.extbuf.EXBW = 1;
			priv.extbuf.WDX = 0;
			priv.extbuf.WDY = 0;
			priv.extbuf.WFFMD = 1;
			priv.extbuf.EMODA = 0;
			priv.extbuf.EMODC = 0;
			priv.extdata.SMPH = 0;
			priv.extdata.SMPV = 0;
			priv.extdata.WW = 31;
			priv.extdata.WH = 31;
			priv.extwrite.WRITE = 1;
		}
		dump.write_vsync(1, iface);
	}

	GSDumpParser parser;
	if (!parser.open("/tmp/test.gs", 4 * 1024 * 1024, &iface))
		return EXIT_FAILURE;

	if (!parser.iterate_until_vsync())
		return EXIT_FAILURE;

	if (use_rdoc)
		device.end_renderdoc_capture();
}
