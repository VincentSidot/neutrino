//! Single canonical error-to-wire mapper shared between plain HTTP JSON
//! (`image_http.zig`) and SSE streaming (`image_sse.zig`) responses (`#181`, `#182`, `#183`).
//!
//! Guarantees that every image generation error carries the exact same `code`,
//! `message`, and structured metadata (`expected`/`got`, `need_mib`/`available_mib`,
//! `max_pixels_now`/`max_pixels_now_edit`, `stage`, `retry_after_ms`) regardless of
//! whether `"stream": true` or `"stream": false` was requested.

const std = @import("std");
const image_gen = @import("image_gen");
const openai = @import("openai.zig");
const transport = @import("http_transport.zig");

const Allocator = std.mem.Allocator;

/// Structured context accompanying an `image_gen.pipeline.Error` (`#181`, `#182`, `#183`).
pub const ErrorDetails = struct {
    vram_shortage: image_gen.vram_plan.VramShortage = .{},
    expected_w: u32 = 0,
    expected_h: u32 = 0,
    got_w: u32 = 0,
    got_h: u32 = 0,
};

/// Canonical error classification used by both plain HTTP and SSE encoders (`#181`).
pub const MappedError = struct {
    status: std.http.Status,
    code: []const u8,
    message: []const u8,
    retry_after_ms: ?u32 = null,
    include_region_dims: bool = false,
    include_vram_shortage: bool = false,
    include_stage_oom: bool = false,
};

const json_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
    .{ .name = "access-control-allow-origin", .value = "*" },
};

const busy_headers = [_]std.http.Header{
    .{ .name = "content-type", .value = "application/json" },
    .{ .name = "retry-after", .value = "2" },
    .{ .name = "access-control-allow-origin", .value = "*" },
};

fn formatVramTooSmallMessage(msg_buf: *[320]u8, sh: image_gen.vram_plan.VramShortage) []const u8 {
    if (sh.fits) |f| {
        if (sh.stage) |st| {
            return std.mem.print(
                msg_buf,
                "requested image size is too large for the memory free now during {s} (need {d} MiB, {d} available). The largest that fits with these proportions is {d}x{d}: ask for that size or smaller.",
                .{ st.asStr(), sh.need_mib, sh.available_mib, f.w, f.h },
            ) catch "requested image size is too large for the memory free now";
        }
        return std.mem.print(
            msg_buf,
            "requested image size is too large for the memory free now (need {d} MiB, {d} available). The largest that fits with these proportions is {d}x{d}: ask for that size or smaller.",
            .{ sh.need_mib, sh.available_mib, f.w, f.h },
        ) catch "requested image size is too large for the memory free now";
    }
    if (sh.stage) |st| {
        return std.mem.print(
            msg_buf,
            "requested image size is too large for the memory free now during {s} (need {d} MiB, {d} available). Nothing fits in the memory free now.",
            .{ st.asStr(), sh.need_mib, sh.available_mib },
        ) catch "requested image size is too large for the memory free now. Nothing fits in the memory free now.";
    }
    if (sh.need_mib > 0 or sh.available_mib > 0) {
        return std.mem.print(
            msg_buf,
            "requested image size is too large for the memory free now (need {d} MiB, {d} available). Nothing fits in the memory free now.",
            .{ sh.need_mib, sh.available_mib },
        ) catch "requested image size is too large for the memory free now. Nothing fits in the memory free now.";
    }
    return "requested image size is too large for the memory free now. Nothing fits in the memory free now.";
}

/// Maps any `image_gen.pipeline.Error` + `details` into its canonical HTTP status, code, and message (`#181`, `#189`).
pub fn mapError(err: image_gen.pipeline.Error, details: ErrorDetails, msg_buf: *[320]u8) MappedError {
    const sh = details.vram_shortage;
    return switch (err) {
        error.VramTooSmall => .{
            .status = .insufficient_storage,
            .code = "vram_too_small",
            .message = formatVramTooSmallMessage(msg_buf, sh),
            .include_vram_shortage = true,
        },
        error.VramLimitExceeded => .{
            .status = .service_unavailable,
            .code = "gpu_busy",
            .message = if (sh.stage) |st|
                std.mem.print(
                    msg_buf,
                    "image generation waiting for GPU VRAM during {s} (need {d} MiB, available {d} MiB)",
                    .{ st.asStr(), sh.need_mib, sh.available_mib },
                ) catch "image generation waiting for GPU VRAM"
            else
                "image generation waiting for GPU VRAM",
            .retry_after_ms = 2000,
            .include_stage_oom = sh.stage != null or sh.need_mib > 0,
        },
        error.RegionSizeMismatch => .{
            .status = .bad_request,
            .code = "region_size_mismatch",
            .message = if (details.expected_w > 0 and details.got_w > 0)
                std.mem.print(
                    msg_buf,
                    "region edit requires output size to equal source image size (expected {d}x{d}, got {d}x{d})",
                    .{ details.expected_w, details.expected_h, details.got_w, details.got_h },
                ) catch "region edit requires output size to equal source image size"
            else
                "region edit requires output size to equal source image size",
            .include_region_dims = details.expected_w > 0 and details.got_w > 0,
        },
        error.InvalidRegion => .{
            .status = .bad_request,
            .code = "invalid_region",
            .message = "invalid region box (expected [y0, x0, y1, x1] in 0..1000 with y0 < y1 and x0 < x1)",
        },
        error.InvalidDimensions => .{
            .status = .bad_request,
            .code = "invalid_dimensions",
            .message = "invalid image dimensions, steps, denoise, or sigma schedule",
        },
        error.InvalidSteps => .{
            .status = .bad_request,
            .code = "invalid_steps",
            .message = "requested steps are outside the allowed range for this image model",
        },
        error.InvalidGuidance => .{
            .status = .bad_request,
            .code = "invalid_guidance",
            .message = "requested guidance is outside the allowed range for this image model",
        },
        error.InvalidPrompt => .{
            .status = .bad_request,
            .code = "invalid_prompt",
            .message = "prompt must not be empty",
        },
        error.InvalidImage, error.ImageTooLarge, error.InvalidBase64 => .{
            .status = .bad_request,
            .code = "invalid_image",
            .message = "unreadable or corrupt source image",
        },
        error.UnsupportedFormat => .{
            .status = .bad_request,
            .code = "unsupported_image_format",
            .message = "unsupported source image format (expected PNG, JPEG, BMP, or PPM)",
        },
        error.InvalidLoraShape, error.UnsupportedLoraFormat => .{
            .status = .bad_request,
            .code = "lora_wrong_model",
            .message = "LoRA adapter is not compatible with this image model",
        },
        error.Cancelled => .{
            .status = .request_timeout,
            .code = "cancelled",
            .message = "image generation cancelled",
        },
        error.OutOfMemory => .{
            .status = .insufficient_storage,
            .code = "out_of_memory",
            .message = if (sh.stage) |st|
                std.mem.print(
                    msg_buf,
                    "out of memory during {s} (need {d} MiB, available {d} MiB)",
                    .{ st.asStr(), sh.need_mib, sh.available_mib },
                ) catch "out of memory during image generation"
            else
                "out of memory during image generation",
            .include_stage_oom = sh.stage != null or sh.need_mib > 0,
        },
        else => .{
            .status = .internal_server_error,
            .code = "image_generation_failed",
            .message = std.mem.print(msg_buf, "image generation failed: {t}", .{err}) catch "image generation failed",
        },
    };
}

/// Appends the shared JSON error fields (`"code":...,"message":...`, plus structured fields) inside an open JSON object.
pub fn appendErrorFields(
    gpa: Allocator,
    out: *std.ArrayList(u8),
    mapped: MappedError,
    details: ErrorDetails,
) Allocator.Error!void {
    try out.appendSlice(gpa, "\"code\":");
    try openai.appendJsonString(gpa, out, mapped.code);
    try out.appendSlice(gpa, ",\"message\":");
    try openai.appendJsonString(gpa, out, mapped.message);
    if (mapped.retry_after_ms) |ms| {
        try out.print(gpa, ",\"retry_after_ms\":{d}", .{ms});
    }
    if (mapped.include_region_dims) {
        try out.print(
            gpa,
            ",\"expected\":{{\"w\":{d},\"h\":{d}}},\"got\":{{\"w\":{d},\"h\":{d}}}",
            .{ details.expected_w, details.expected_h, details.got_w, details.got_h },
        );
    }
    if (mapped.include_vram_shortage) {
        const s = details.vram_shortage;
        try out.print(
            gpa,
            ",\"need_mib\":{d},\"available_mib\":{d},\"max_pixels_now\":{d},\"max_pixels_now_edit\":{d}",
            .{ s.need_mib, s.available_mib, s.max_pixels_now, s.max_pixels_now_edit },
        );
        if (s.stage) |st| {
            try out.print(gpa, ",\"stage\":\"{s}\"", .{st.asStr()});
        }
        if (s.fits) |f| {
            try out.print(gpa, ",\"fits\":{{\"w\":{d},\"h\":{d}}}", .{ f.w, f.h });
        } else {
            try out.appendSlice(gpa, ",\"fits\":null");
        }
    } else if (mapped.include_stage_oom) {
        const s = details.vram_shortage;
        if (s.stage) |st| try out.print(gpa, ",\"stage\":\"{s}\"", .{st.asStr()});
        if (s.need_mib > 0) try out.print(gpa, ",\"need_mib\":{d}", .{s.need_mib});
        if (s.available_mib > 0) try out.print(gpa, ",\"available_mib\":{d}", .{s.available_mib});
    }
}

/// Formats a plain HTTP JSON error body `{"error":{...}}\n` (`#181`).
pub fn formatHttpErrorBody(
    gpa: Allocator,
    err: image_gen.pipeline.Error,
    details: ErrorDetails,
) Allocator.Error!struct { status: std.http.Status, retry_after: bool, body: []u8 } {
    var msg_buf: [320]u8 = undefined;
    const mapped = mapError(err, details, &msg_buf);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"error\":{");
    try appendErrorFields(gpa, &out, mapped, details);
    try out.appendSlice(gpa, "}}\n");
    return .{
        .status = mapped.status,
        .retry_after = mapped.retry_after_ms != null,
        .body = try out.toOwnedSlice(gpa),
    };
}

/// Writes a plain HTTP error response using `mapError` (`#181`).
pub fn respondHttpError(
    gpa: Allocator,
    req: *std.http.Server.Request,
    err: image_gen.pipeline.Error,
    details: ErrorDetails,
) (std.http.Server.Request.ExpectContinueError || Allocator.Error)!void {
    const built = try formatHttpErrorBody(gpa, err, details);
    defer gpa.free(built.body);
    try req.respond(built.body, .{
        .status = built.status,
        .extra_headers = if (built.retry_after) &busy_headers else &json_headers,
    });
}

/// Writes a single SSE `{"type":"error",...}` frame using `mapError` (`#181`).
pub fn writeSseError(
    gpa: Allocator,
    scratch: *std.ArrayList(u8),
    sse: transport.SseWriter,
    err: image_gen.pipeline.Error,
    details: ErrorDetails,
) Allocator.Error!void {
    var msg_buf: [320]u8 = undefined;
    const mapped = mapError(err, details, &msg_buf);
    scratch.clearRetainingCapacity();
    try scratch.appendSlice(gpa, "data: {\"type\":\"error\",");
    try appendErrorFields(gpa, scratch, mapped, details);
    try scratch.appendSlice(gpa, "}\n\n");
    _ = sse.writeAndFlush(scratch.items);
}

// =============================================================================
// Table test (#181)
// =============================================================================

test "table test: every image error carries identical code and message in plain HTTP and SSE (#181)" {
    const gpa = std.testing.allocator;
    const Case = struct {
        err: image_gen.pipeline.Error,
        details: ErrorDetails,
        expected_code: []const u8,
        expected_status: std.http.Status,
    };
    const cases = [_]Case{
        .{
            .err = error.RegionSizeMismatch,
            .details = .{ .expected_w = 1264, .expected_h = 848, .got_w = 2528, .got_h = 1696 },
            .expected_code = "region_size_mismatch",
            .expected_status = .bad_request,
        },
        .{
            .err = error.InvalidRegion,
            .details = .{},
            .expected_code = "invalid_region",
            .expected_status = .bad_request,
        },
        .{
            .err = error.InvalidDimensions,
            .details = .{},
            .expected_code = "invalid_dimensions",
            .expected_status = .bad_request,
        },
        .{
            .err = error.InvalidPrompt,
            .details = .{},
            .expected_code = "invalid_prompt",
            .expected_status = .bad_request,
        },
        .{
            .err = error.InvalidImage,
            .details = .{},
            .expected_code = "invalid_image",
            .expected_status = .bad_request,
        },
        .{
            .err = error.UnsupportedFormat,
            .details = .{},
            .expected_code = "unsupported_image_format",
            .expected_status = .bad_request,
        },
        .{
            .err = error.InvalidLoraShape,
            .details = .{},
            .expected_code = "lora_wrong_model",
            .expected_status = .bad_request,
        },
        .{
            .err = error.VramTooSmall,
            .details = .{ .vram_shortage = .{
                .need_mib = 19527,
                .available_mib = 15455,
                .max_pixels_now = 4300800,
                .max_pixels_now_edit = 3211264,
                .stage = .denoise,
                .fits = .{ .w = 2384, .h = 1344 },
            } },
            .expected_code = "vram_too_small",
            .expected_status = .insufficient_storage,
        },
        .{
            .err = error.VramTooSmall,
            .details = .{ .vram_shortage = .{
                .need_mib = 12000,
                .available_mib = 6000,
                .max_pixels_now = 0,
                .max_pixels_now_edit = 0,
                .stage = .encode,
                .fits = null,
            } },
            .expected_code = "vram_too_small",
            .expected_status = .insufficient_storage,
        },
        .{
            .err = error.VramLimitExceeded,
            .details = .{ .vram_shortage = .{ .need_mib = 9800, .available_mib = 8200, .stage = .denoise } },
            .expected_code = "gpu_busy",
            .expected_status = .service_unavailable,
        },
        .{
            .err = error.OutOfMemory,
            .details = .{ .vram_shortage = .{ .need_mib = 10400, .available_mib = 9600, .stage = .denoise } },
            .expected_code = "out_of_memory",
            .expected_status = .insufficient_storage,
        },
        .{
            .err = error.Cancelled,
            .details = .{},
            .expected_code = "cancelled",
            .expected_status = .request_timeout,
        },
    };

    for (cases) |c| {
        const plain = try formatHttpErrorBody(gpa, c.err, c.details);
        defer gpa.free(plain.body);
        try std.testing.expectEqual(c.expected_status, plain.status);

        var sse_buf: [1024]u8 = undefined;
        var w = std.Io.Writer.fixed(&sse_buf);
        var scratch: std.ArrayList(u8) = .empty;
        defer scratch.deinit(gpa);
        try writeSseError(gpa, &scratch, .{ .raw_writer = &w }, c.err, c.details);
        const sse_raw = w.buffered();
        try std.testing.expect(std.mem.startsWith(u8, sse_raw, "data: "));
        const sse_json = std.mem.trimEnd(u8, sse_raw["data: ".len..], "\n");

        const p_plain = try std.json.parseFromSlice(std.json.Value, gpa, plain.body, .{});
        defer p_plain.deinit();
        const p_sse = try std.json.parseFromSlice(std.json.Value, gpa, sse_json, .{});
        defer p_sse.deinit();

        const po = p_plain.value.object.get("error").?.object;
        const so = p_sse.value.object;
        try std.testing.expectEqualStrings(c.expected_code, po.get("code").?.string);
        try std.testing.expectEqualStrings(po.get("code").?.string, so.get("code").?.string);
        try std.testing.expectEqualStrings(po.get("message").?.string, so.get("message").?.string);

        if (c.err == error.RegionSizeMismatch) {
            try std.testing.expectEqual(@as(i64, 1264), po.get("expected").?.object.get("w").?.integer);
            try std.testing.expectEqual(@as(i64, 848), so.get("expected").?.object.get("h").?.integer);
            try std.testing.expectEqual(@as(i64, 2528), so.get("got").?.object.get("w").?.integer);
            try std.testing.expectEqual(@as(i64, 1696), po.get("got").?.object.get("h").?.integer);
        }
        if (c.err == error.VramTooSmall) {
            try std.testing.expectEqual(@as(i64, @intCast(c.details.vram_shortage.max_pixels_now_edit)), po.get("max_pixels_now_edit").?.integer);
            try std.testing.expectEqual(@as(i64, @intCast(c.details.vram_shortage.max_pixels_now_edit)), so.get("max_pixels_now_edit").?.integer);
            if (c.details.vram_shortage.fits) |f| {
                try std.testing.expectEqual(@as(i64, f.w), po.get("fits").?.object.get("w").?.integer);
                try std.testing.expectEqual(@as(i64, f.h), po.get("fits").?.object.get("h").?.integer);
                try std.testing.expectEqual(@as(i64, f.w), so.get("fits").?.object.get("w").?.integer);
                try std.testing.expectEqual(@as(i64, f.h), so.get("fits").?.object.get("h").?.integer);
                try std.testing.expect(std.mem.find(u8, po.get("message").?.string, "The largest that fits with these proportions is 2384x1344: ask for that size or smaller.") != null);
            } else {
                try std.testing.expect(po.get("fits").? == .null);
                try std.testing.expect(so.get("fits").? == .null);
                try std.testing.expect(std.mem.find(u8, po.get("message").?.string, "Nothing fits in the memory free now.") != null);
            }
        }
    }
}
