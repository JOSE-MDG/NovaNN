/**
 * @file HazardKernel.hpp
 * @brief Device kernel launchers used by the engine-stream test suite.
 */

#pragma once

/// @brief Writes one int through @p stream for null-stream probe tests.
extern "C" void novaTestNullWrite(int *dst, int value, void *stream);

/// @brief Writes @p value to @p n floats through @p stream.
extern "C" void novaTestWriteFloat(float *dst, int n, float value,
                                   void *stream);

/// @brief Scales @p n floats from @p src into @p dst through @p stream.
extern "C" void novaTestScaleInto(const float *src, float *dst, int n,
                                  float scale, void *stream);
