/**
 * @file ops.h
 * @brief Entry point of the operation layer.
 *
 * @details
 * Umbrella header: includes the operation headers registered so far
 * and defines the dispatch identities shared by all operations.
 */

#pragma once

#include <stdint.h>

#include <ncore/ops/dispatch/reduction/unary.h>
#include <ncore/ops/meta/reduction/unary.h>
#include <ncore/ops/reduction/punary.h>
#include <ncore/ops/reduction/unary.h>

/**
 * @enum OpKind
 * @brief Operation identity for dispatch.
 *
 * Backed by a @c uint8_t underlying type and pinned to sequential
 * values so the variant table indexes them directly. New operations
 * append a member before @c kOpKindCount.
 */
typedef enum OpKind : uint8_t {
  kSumOp = 0,   ///< Sum reduction over axes.
  kOpKindCount, ///< Number of dispatched operations.
} OpKind;
