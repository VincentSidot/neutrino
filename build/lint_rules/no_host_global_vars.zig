//! Disallows mutable global `var` declarations on the host while permitting
//! GPU device `addrspace(.shared)` / `addrspace(.global)` / `addrspace(.constant)`
//! kernel buffers required by NVPTX.

const std = @import("std");
const zlinter = @import("zlinter");
const Ast = std.zig.Ast;

/// Configuration for the `no_host_global_vars` custom rule.
pub const Config = struct {
    /// Problem severity (`off`, `warning`, or `error`).
    severity: zlinter.rules.LintProblemSeverity = .@"error",
};

/// Builds and returns the `no_host_global_vars` rule.
pub fn buildRule(options: zlinter.rules.RuleOptions) zlinter.rules.LintRule {
    _ = options;
    return .{
        .rule_id = "no_host_global_vars",
        .run = &run,
    };
}

fn run(
    rule: zlinter.rules.LintRule,
    session: *zlinter.session.LintSession,
    doc: *const zlinter.session.LintDocument,
    options: zlinter.rules.RunOptions,
) zlinter.rules.RunError!?zlinter.results.LintResult {
    const config = options.getConfig(Config);
    if (config.severity == .off) return null;

    const abs_path = doc.fileAbsPath(session);
    if (std.mem.find(u8, abs_path, "/src/") == null) return null;

    const session_arena = session.runtime.sessionArena();
    var problems: std.ArrayList(zlinter.results.LintProblem) = .empty;
    errdefer problems.deinit(session_arena);

    const tree = doc.tree(session);
    var index: u32 = @backingInt(Ast.Node.Index.root);
    while (index < tree.nodes.len) : (index += 1) {
        var buf: [2]Ast.Node.Index = undefined;
        const parent: Ast.Node.Index = @fromBackingInt(@intCast(index));
        const container = tree.fullContainerDecl(&buf, parent) orelse continue;
        for (container.ast.members) |node| {
            const decl = tree.fullVarDecl(node) orelse continue;
            if (tree.tokenTag(decl.ast.mut_token) != .keyword_var) continue;
            // NVPTX kernel shared/global/constant address-space buffers are required by the hardware ABI.
            if (decl.ast.addrspace_node.unwrap() != null) continue;
            if (doc.isEnclosedInTestBlock(session, node)) continue;

            try problems.append(session_arena, .{
                .rule_id = rule.rule_id,
                .severity = config.severity,
                .start = .startOfNode(tree, node),
                .end = .endOfNode(tree, node),
                .message = try session_arena.dupe(
                    u8,
                    "Global mutable `var` is disallowed on host; pass state explicitly (or disable with justification)",
                ),
            });
        }
    }

    return if (problems.items.len > 0)
        try zlinter.results.LintResult.init(doc.file_id, problems.items)
    else
        null;
}
