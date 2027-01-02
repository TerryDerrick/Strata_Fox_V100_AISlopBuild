// src/core/sm70_ungate_test.cpp - BM-V7a: STRATA_SM70_UNGATE parsing and the KQP card guard.  Unset / 0 = every gate as before (8.0+ only); 1 / all = every
// audited gate; a comma list names them (router, qsa_index, kqp).  Only compute capability 7.x is ever affected.
#include "strata/core/kqp_parallel.hpp"
#include "strata/kernels/sm70_ungate.hpp"

#include <cstdint>
#include <cstdio>

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL line %d: %s\n", __LINE__, #c); ++fails; } } while (0)

int main() {
    using strata::kernels::sm70_ungate_spec;
    CHECK(!sm70_ungate_spec(nullptr, "router"));   // the default: gated
    CHECK(!sm70_ungate_spec("", "router"));
    CHECK(!sm70_ungate_spec("0", "router"));
    CHECK(sm70_ungate_spec("1", "router"));
    CHECK(sm70_ungate_spec("all", "kqp"));
    CHECK(sm70_ungate_spec("router", "router"));
    CHECK(!sm70_ungate_spec("router", "qsa_index"));
    CHECK(sm70_ungate_spec("router,qsa_index", "qsa_index"));
    CHECK(sm70_ungate_spec("kqp,router", "router"));
    CHECK(!sm70_ungate_spec("routerx", "router"));
    CHECK(!sm70_ungate_spec("qsa", "qsa_index"));
    CHECK(!sm70_ungate_spec("head", "router"));
    // the KQP card guard: 8.0+ as before, 7.x only with the switch
    const uint64_t v32 = 32ull << 30;
    CHECK(strata::core::kqp_parallel_card_props_ok(8, 6, 0, v32, 80));
    CHECK(!strata::core::kqp_parallel_card_props_ok(7, 0, 0, v32, 80));
    CHECK(strata::core::kqp_parallel_card_props_ok(7, 0, 0, v32, 80, true));
    CHECK(!strata::core::kqp_parallel_card_props_ok(6, 1, 0, v32, 80, true));     // Pascal never
    CHECK(!strata::core::kqp_parallel_card_props_ok(7, 0, 1, v32, 80, true));     // integrated never
    CHECK(!strata::core::kqp_parallel_card_props_ok(7, 0, 0, 4ull << 30, 80, true));   // the VRAM floor stays
    if (fails == 0) std::printf("sm70_ungate_test: ok\n");
    return fails == 0 ? 0 : 1;
}
