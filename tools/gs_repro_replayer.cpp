// SPDX-FileCopyrightText: 2024 Arntzen Software AS
// SPDX-FileContributor: Hans-Kristian Arntzen
// SPDX-License-Identifier: LGPL-3.0+

#include "cli_parser.hpp"
#include "gs_interface.hpp"
#include "gs_dump_parser.hpp"
#include "device.hpp"
#include "context.hpp"
#include "stb_image.h"
#include "stb_image_write.h"
#include "logging.hpp"
#include "rapidjson_wrapper.hpp"
#include "os_filesystem.hpp"
#include "path_utils.hpp"
#include <cmath>

using namespace Util;
using namespace Granite;
using namespace Vulkan;
using namespace rapidjson;
using namespace ParallelGS;

static void print_help()
{
	LOGI("Usage: parallel-gs-repro [--dir <folder>] [--update] [--ssaa <rate>] [--reference-tag <tag>] [--prefer-device-local-vram] [--fast-msaa] [--coarse-tile-bias <n>] [--extended-simple-variants]\n");
}

static bool compare_reference_image(const u8vec4 *new_pixels, const unsigned char *ref_pixels,
                                    int w, int h)
{
	size_t mismatches = 0;
	int first_x = -1;
	int first_y = -1;
	u8vec4 first_new = {};
	uint8_t first_ref[4] = {};

	for (int y = 0; y < h; y++)
	{
		for (int x = 0; x < w; x++)
		{
			auto &new_pix = new_pixels[y * w + x];
			auto *ref = ref_pixels + (y * w + x) * 4;
			if (new_pix.x != ref[0] || new_pix.y != ref[1] || new_pix.z != ref[2] || new_pix.w != ref[3])
			{
				if (mismatches == 0)
				{
					first_x = x;
					first_y = y;
					first_new = new_pix;
					for (int c = 0; c < 4; c++)
						first_ref[c] = ref[c];
				}
				mismatches++;
			}
		}
	}

	if (mismatches != 0)
	{
		LOGE("Reference image differs in %zu/%d pixels; first mismatch at (%d, %d): got (%u, %u, %u, %u), expected (%u, %u, %u, %u).\n",
		     mismatches, w * h, first_x, first_y,
		     first_new.x, first_new.y, first_new.z, first_new.w,
		     first_ref[0], first_ref[1], first_ref[2], first_ref[3]);
		return false;
	}

	LOGI("Reference image is bit-exact (%d x %d RGBA).\n", w, h);
	return true;
}

static const char *pressure_cause_json_names[PressureCauseCount] = {
	"numPressureCausePrimitives",
	"numPressureCauseRenderPasses",
	"numPressureCauseImageMemory",
	"numPressureCauseScratchMemory",
	"numPressureCauseCopies",
	"numPressureCausePalettes",
};

struct VariantCountJsonMap
{
	const char *name;
	uint32_t FlushStats::*member;
};

static const VariantCountJsonMap variant_count_json_names[] = {
	{ "numSimpleShadingPasses", &FlushStats::num_simple_shading_passes },
	{ "numSimpleNoTexturePasses", &FlushStats::num_simple_no_texture_passes },
	{ "numSimpleNoMipEligiblePasses", &FlushStats::num_simple_no_mip_eligible_passes },
	{ "numNoFogDitherDateEligiblePasses", &FlushStats::num_no_fog_dither_date_eligible_passes },
	{ "numSimpleShadingPrimitives", &FlushStats::num_simple_shading_primitives },
	{ "numSimpleNoTexturePrimitives", &FlushStats::num_simple_no_texture_primitives },
	{ "numSimpleNoMipEligiblePrimitives", &FlushStats::num_simple_no_mip_eligible_primitives },
	{ "numNoFogDitherDateEligiblePrimitives", &FlushStats::num_no_fog_dither_date_eligible_primitives },
};
static constexpr uint32_t VariantCountCount = sizeof(variant_count_json_names) / sizeof(variant_count_json_names[0]);

static constexpr uint32_t ExtSimpleFamilyDispatchBit = 1u << 0;
static constexpr uint32_t ExtFastMSAADispatchBit = 1u << 1;
static constexpr uint32_t ExtQwordClearDispatchBit = 1u << 2;
static constexpr uint32_t ext_variant_count_bit(uint32_t i) { return 1u << (3 + i); }
static constexpr uint32_t ext_pressure_cause_bit(uint32_t i) { return 1u << (11 + i); }

static bool parse_flush_stats(Document &doc, FlushStats &stats, uint32_t &extended_mask)
{
	stats.num_primitives = doc["numPrimitives"].GetUint();
	stats.allocated_image_memory = doc["allocatedImageMemory"].GetUint64();
	stats.allocated_scratch_memory = doc["allocatedScratchMemory"].GetUint64();
	stats.num_copies = doc["numCopies"].GetUint();
	stats.num_copy_barriers = doc["numCopyBarriers"].GetUint();
	stats.num_palette_updates = doc["numPaletteUpdates"].GetUint();
	stats.num_render_passes = doc["numRenderPasses"].GetUint();

	extended_mask = 0;
	const bool has_family = doc.HasMember("numSimpleFamilyDispatches");
	const bool has_legacy_family = doc.HasMember("numSimpleShadingDispatches");
	if (has_family || has_legacy_family)
	{
		stats.num_simple_family_dispatches = has_family ?
			doc["numSimpleFamilyDispatches"].GetUint() : doc["numSimpleShadingDispatches"].GetUint();
		extended_mask |= ExtSimpleFamilyDispatchBit;
	}
	if (doc.HasMember("numFastMSAADispatches"))
	{
		stats.num_fast_msaa_dispatches = doc["numFastMSAADispatches"].GetUint();
		extended_mask |= ExtFastMSAADispatchBit;
	}
	if (doc.HasMember("numQwordClearDispatches"))
	{
		stats.num_qword_clear_dispatches = doc["numQwordClearDispatches"].GetUint();
		extended_mask |= ExtQwordClearDispatchBit;
	}
	for (uint32_t i = 0; i < VariantCountCount; i++)
	{
		const auto &entry = variant_count_json_names[i];
		if (doc.HasMember(entry.name))
		{
			stats.*(entry.member) = doc[entry.name].GetUint();
			extended_mask |= ext_variant_count_bit(i);
		}
	}
	for (uint32_t i = 0; i < PressureCauseCount; i++)
	{
		if (doc.HasMember(pressure_cause_json_names[i]))
		{
			stats.num_pressure_causes[i] = doc[pressure_cause_json_names[i]].GetUint();
			extended_mask |= ext_pressure_cause_bit(i);
		}
	}
	return true;
}

template <typename Alloc>
static void serialize_flush_stats(Value &value, const FlushStats &stats, Alloc &allocator)
{
	value.AddMember("numPrimitives", stats.num_primitives, allocator);
	value.AddMember("allocatedImageMemory", uint64_t(stats.allocated_image_memory), allocator);
	value.AddMember("allocatedScratchMemory", uint64_t(stats.allocated_scratch_memory), allocator);
	value.AddMember("numCopies", stats.num_copies, allocator);
	value.AddMember("numCopyBarriers", stats.num_copy_barriers, allocator);
	value.AddMember("numPaletteUpdates", stats.num_palette_updates, allocator);
	value.AddMember("numRenderPasses", stats.num_render_passes, allocator);
	value.AddMember("numSimpleFamilyDispatches", stats.num_simple_family_dispatches, allocator);
	value.AddMember("numFastMSAADispatches", stats.num_fast_msaa_dispatches, allocator);
	value.AddMember("numQwordClearDispatches", stats.num_qword_clear_dispatches, allocator);
	value.AddMember("numSimpleShadingPasses", stats.num_simple_shading_passes, allocator);
	value.AddMember("numSimpleNoTexturePasses", stats.num_simple_no_texture_passes, allocator);
	value.AddMember("numSimpleNoMipEligiblePasses", stats.num_simple_no_mip_eligible_passes, allocator);
	value.AddMember("numNoFogDitherDateEligiblePasses", stats.num_no_fog_dither_date_eligible_passes, allocator);
	value.AddMember("numSimpleShadingPrimitives", stats.num_simple_shading_primitives, allocator);
	value.AddMember("numSimpleNoTexturePrimitives", stats.num_simple_no_texture_primitives, allocator);
	value.AddMember("numSimpleNoMipEligiblePrimitives", stats.num_simple_no_mip_eligible_primitives, allocator);
	value.AddMember("numNoFogDitherDateEligiblePrimitives", stats.num_no_fog_dither_date_eligible_primitives, allocator);
	for (uint32_t i = 0; i < PressureCauseCount; i++)
		value.AddMember(StringRef(pressure_cause_json_names[i]), stats.num_pressure_causes[i], allocator);
}

static bool compare_flush_stats(const FlushStats &new_stats, const FlushStats &old_stats, bool strict_copies,
                                uint32_t compare_mask)
{
	bool has_mismatch = false;
	LOGI("numPrimitives: %u -> %u\n", old_stats.num_primitives, new_stats.num_primitives);
	if (new_stats.num_primitives != old_stats.num_primitives)
	{
		LOGE("numPrimitives mismatch.\n");
		has_mismatch = true;
	}

	LOGI("numCopies: %u -> %u\n", old_stats.num_copies, new_stats.num_copies);
	if (new_stats.num_copies != old_stats.num_copies)
	{
		if (strict_copies)
		{
			LOGE("numCopies mismatch.\n");
			has_mismatch = true;
		}
		else
			LOGI("numCopies differs with a separate CPU VRAM shadow.\n");
	}

	LOGI("numCopyBarriers: %u -> %u\n", old_stats.num_copy_barriers, new_stats.num_copy_barriers);
	if (new_stats.num_copy_barriers != old_stats.num_copy_barriers)
	{
		if (strict_copies)
		{
			LOGE("numCopyBarriers mismatch.\n");
			has_mismatch = true;
		}
		else
			LOGI("numCopyBarriers differs with a separate CPU VRAM shadow.\n");
	}

	LOGI("numRenderPasses: %u -> %u\n", old_stats.num_render_passes, new_stats.num_render_passes);
	if (new_stats.num_render_passes != old_stats.num_render_passes)
	{
		LOGE("numRenderPasses mismatch.\n");
		has_mismatch = true;
	}

	LOGI("numPaletteUpdates: %u -> %u\n", old_stats.num_palette_updates, new_stats.num_palette_updates);
	if (new_stats.num_palette_updates != old_stats.num_palette_updates)
	{
		LOGE("numPaletteUpdates mismatch.\n");
		has_mismatch = true;
	}

	LOGI("allocatedImageMemory: %llu -> %llu\n",
	     static_cast<unsigned long long>(old_stats.allocated_image_memory),
	     static_cast<unsigned long long>(new_stats.allocated_image_memory));
	if (new_stats.allocated_image_memory != old_stats.allocated_image_memory)
	{
		LOGE("allocatedImageMemory mismatch.\n");
		has_mismatch = true;
	}

	LOGI("allocatedScratchMemory: %llu -> %llu\n",
	     static_cast<unsigned long long>(old_stats.allocated_scratch_memory),
	     static_cast<unsigned long long>(new_stats.allocated_scratch_memory));
	if (new_stats.allocated_scratch_memory != old_stats.allocated_scratch_memory)
	{
		LOGE("allocatedScratchMemory mismatch.\n");
		has_mismatch = true;
	}

	const auto compare_optional_count = [&](const char *name, uint32_t old_count, uint32_t new_count, uint32_t bit) {
		if ((compare_mask & bit) == 0)
			return;
		LOGI("%s: %u -> %u\n", name, old_count, new_count);
		if (old_count != new_count)
		{
			LOGE("%s mismatch.\n", name);
			has_mismatch = true;
		}
	};
	compare_optional_count("numSimpleFamilyDispatches",
	                       old_stats.num_simple_family_dispatches, new_stats.num_simple_family_dispatches,
	                       ExtSimpleFamilyDispatchBit);
	compare_optional_count("numFastMSAADispatches",
	                       old_stats.num_fast_msaa_dispatches, new_stats.num_fast_msaa_dispatches,
	                       ExtFastMSAADispatchBit);
	compare_optional_count("numQwordClearDispatches",
	                       old_stats.num_qword_clear_dispatches, new_stats.num_qword_clear_dispatches,
	                       ExtQwordClearDispatchBit);
	for (uint32_t i = 0; i < VariantCountCount; i++)
	{
		const auto &entry = variant_count_json_names[i];
		compare_optional_count(entry.name, old_stats.*(entry.member), new_stats.*(entry.member),
		                       ext_variant_count_bit(i));
	}
	for (uint32_t i = 0; i < PressureCauseCount; i++)
	{
		compare_optional_count(pressure_cause_json_names[i],
		                       old_stats.num_pressure_causes[i], new_stats.num_pressure_causes[i],
		                       ext_pressure_cause_bit(i));
	}

	return !has_mismatch;
}

static bool run_gs_dump(OSFilesystem &fs, Device &device, const std::string &path, bool update,
                        SuperSampling super_sampling, const std::string &reference_tag,
                        bool prefer_device_local_vram, bool fast_msaa, uint32_t coarse_tile_bias,
                        bool extended_simple_variants)
{
	LOGI("=== Testing %s ===\n", path.c_str());

	auto iface = std::make_unique<GSInterface>();
	GSOptions opts = {};
	opts.super_sampling = super_sampling;
	opts.prefer_device_local_vram = prefer_device_local_vram;
	opts.enable_extended_simple_variants = extended_simple_variants;

	if (!iface->init(&device, opts))
	{
		LOGE("Failed to initialize GS replayer.\n");
		return false;
	}

	DebugMode debug_mode = {};
	debug_mode.deterministic_timeline_query = true;
	iface->set_debug_mode(debug_mode);

	Hacks hacks = {};
	hacks.fast_msaa = fast_msaa;
	hacks.coarse_tile_bias = coarse_tile_bias;
	iface->set_hacks(hacks);

	GSDumpParser parser;
	if (!parser.open(path.c_str(), opts.vram_size, iface.get()))
	{
		LOGE("Failed to open dump: %s\n", path.c_str());
		return false;
	}

	while (parser.iterate_until_vsync()) {}
	auto result = parser.consume_vsync_result();

	if (!result.image)
	{
		LOGE("No image retrieved from vsync result.\n");
		return false;
	}

	BufferHandle readback;
	{
		auto cmd = device.request_command_buffer();
		cmd->image_barrier(*result.image, VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL,
						   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
						   VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT, 0,
						   VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

		BufferCreateInfo bufinfo = {};
		bufinfo.size = result.image->get_width() * result.image->get_height() * sizeof(uint32_t);
		bufinfo.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		bufinfo.domain = BufferDomain::CachedHost;
		readback = device.create_buffer(bufinfo);
		cmd->copy_image_to_buffer(*readback, *result.image, 0,  {},
		                          { result.image->get_width(), result.image->get_height(), 1 },
		                          0, 0, { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 });
		cmd->barrier(VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
					 VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);
		device.submit(cmd);
		device.wait_idle();
	}

	FlushStats flush_stats = iface->consume_flush_stats();
	auto *pixels = static_cast<u8vec4 *>(device.map_host_buffer(*readback, MEMORY_ACCESS_READ_BIT));

	const std::string reference_base = path + (reference_tag.empty() ? std::string() : "." + reference_tag);
	auto ref_png_path = reference_base + ".reference.png";
	auto ref_json_path = reference_base + ".reference.json";
	int w, h, c;
	struct stbi_deleter { void operator()(unsigned char *ptr) { stbi_image_free(ptr); } };
	std::unique_ptr<unsigned char, stbi_deleter> ref_buffer{stbi_load(ref_png_path.c_str(), &w, &h, &c, 4)};

	if (!ref_buffer && !update)
	{
		LOGE("Missing or unreadable reference image: %s (use --update deliberately to regenerate).\n", ref_png_path.c_str());
		return false;
	}

	if (ref_buffer && !update)
	{
		bool mismatch_dimensions = w != int(result.image->get_width()) || h != int(result.image->get_height());
		if (mismatch_dimensions)
			LOGE("Mismatch in vsync image dimensions.\n");

		if (mismatch_dimensions || !compare_reference_image(pixels, ref_buffer.get(), w, h))
		{
			auto fault_png_path = path + ".fault.png";
			LOGI("Writing faulting image to %s.\n", fault_png_path.c_str());
			if (!stbi_write_png(fault_png_path.c_str(), int(result.image->get_width()), int(result.image->get_height()), 4,
			                    pixels, int(result.image->get_width()) * 4))
				LOGE("Failed to write faulting image to %s.\n", fault_png_path.c_str());
			return false;
		}
	}

	if (update)
	{
		w = int(result.image->get_width());
		h = int(result.image->get_height());

		if (!stbi_write_png(ref_png_path.c_str(), w, h, 4, pixels, w * 4))
		{
			LOGE("Failed to write reference image to %s.\n", ref_png_path.c_str());
			return false;
		}
	}

	Document doc;
	bool has_json = false;
	auto file_handle = fs.open(ref_json_path, FileMode::ReadOnly);
	if (!file_handle && !update)
	{
		LOGE("Missing reference JSON: %s (use --update deliberately to regenerate).\n", ref_json_path.c_str());
		return false;
	}

	if (file_handle)
	{
		auto map = file_handle->map();
		if (!map)
		{
			LOGE("Failed to map %s for reading.\n", ref_json_path.c_str());
			return false;
		}

		doc.Parse(map->data<char>(), map->get_size());
		if (doc.HasParseError())
		{
			LOGE("Failed to parse JSON: %s\n", ref_json_path.c_str());
			return false;
		}
		has_json = true;
	}

	if (has_json)
	{
		FlushStats parsed_stats = {};
		uint32_t extended_mask = 0;
		parse_flush_stats(doc, parsed_stats, extended_mask);
		if (!compare_flush_stats(flush_stats, parsed_stats, !prefer_device_local_vram, extended_mask) && !update)
			return false;
	}

	if (update)
	{
		Document write_doc;
		auto &obj = write_doc.SetObject();
		serialize_flush_stats(obj, flush_stats, write_doc.GetAllocator());
		StringBuffer strbuf;
		PrettyWriter<StringBuffer> writer{strbuf};
		write_doc.Accept(writer);

		file_handle = fs.open(ref_json_path, FileMode::WriteOnly);
		if (!file_handle)
		{
			LOGE("Failed to open %s for writing.\n", ref_json_path.c_str());
			return false;
		}

		auto map = file_handle->map_write(strbuf.GetLength());
		if (!map)
		{
			LOGE("Failed to map %s for writing.\n", ref_json_path.c_str());
			return false;
		}

		memcpy(map->mutable_data(), strbuf.GetString(), strbuf.GetLength());
	}

	return true;
}

static int main_inner(const std::string &path, bool update, SuperSampling super_sampling,
                      const std::string &reference_tag, bool prefer_device_local_vram, bool fast_msaa, uint32_t coarse_tile_bias,
                      bool extended_simple_variants)
{
	OSFilesystem fs(".");

	if (!Context::init_loader(nullptr))
		return EXIT_FAILURE;
	Context ctx;
	Device dev;
	if (!ctx.init_instance_and_device(nullptr, 0, nullptr, 0,
	                                  CONTEXT_CREATION_ENABLE_PUSH_DESCRIPTOR_BIT |
	                                  CONTEXT_CREATION_ENABLE_DESCRIPTOR_HEAP_BIT |
									  CONTEXT_CREATION_ENABLE_DESCRIPTOR_BUFFER_BIT))
		return EXIT_FAILURE;
	dev.set_context(ctx);

	auto files = fs.list(path);
	for (auto &file : files)
	{
		if (file.type == PathType::File && Path::ext(file.path) == "gs")
		{
			if (!run_gs_dump(fs, dev, file.path, update, super_sampling, reference_tag,
			                 prefer_device_local_vram, fast_msaa, coarse_tile_bias, extended_simple_variants))
				return EXIT_FAILURE;
		}
	}

	return EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
	std::string path;
	bool update = false;
	SuperSampling super_sampling = SuperSampling::X8;
	std::string reference_tag;
	bool prefer_device_local_vram = false;
	bool fast_msaa = false;
	uint32_t coarse_tile_bias = 0;
	bool extended_simple_variants = false;
	CLICallbacks cbs;
	cbs.add("--help", [&](CLIParser &parser) { print_help(); parser.end(); });
	cbs.add("--dir", [&](CLIParser &parser) { path = parser.next_string(); });
	cbs.add("--update", [&](CLIParser &) { update = true; });
	cbs.add("--ssaa", [&](CLIParser &parser) { super_sampling = SuperSampling(parser.next_uint()); });
	cbs.add("--reference-tag", [&](CLIParser &parser) { reference_tag = parser.next_string(); });
	cbs.add("--prefer-device-local-vram", [&](CLIParser &) { prefer_device_local_vram = true; });
	cbs.add("--fast-msaa", [&](CLIParser &) { fast_msaa = true; });
	cbs.add("--coarse-tile-bias", [&](CLIParser &parser) { coarse_tile_bias = parser.next_uint(); });
	cbs.add("--extended-simple-variants", [&](CLIParser &) { extended_simple_variants = true; });

	CLIParser parser(std::move(cbs), argc - 1, argv + 1);
	if (!parser.parse())
		return EXIT_FAILURE;
	if (parser.is_ended_state())
		return EXIT_SUCCESS;

	if (path.empty())
	{
		LOGE("Must provide --dir.\n");
		return EXIT_FAILURE;
	}

	return main_inner(path, update, super_sampling, reference_tag, prefer_device_local_vram, fast_msaa, coarse_tile_bias,
	                  extended_simple_variants);
}
