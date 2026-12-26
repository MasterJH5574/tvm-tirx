/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file cast_helpers.h
 * \brief When a fact about an integer value also holds for a cast of it.
 */
#ifndef TVM_SYM_CAST_HELPERS_H_
#define TVM_SYM_CAST_HELPERS_H_

#include <tvm/sym/analyzer.h>

namespace tvm {
namespace sym {

/*!
 * \brief Whether a cast between integer types can change a value of the source type.
 *
 * For example, a uint32 value of 2^31 or more becomes negative as an int32.
 */
inline bool CastCanChangeValue(const PrimType& from, const PrimType& to) {
  auto is_integer = [](const PrimType& ty) {
    return ty.MatchesCode(DLDataTypeCode::kDLInt, DLDataTypeCode::kDLUInt);
  };
  if (!is_integer(from)) return false;
  if (to.MatchesCode(DLDataTypeCode::kDLBool)) return true;
  if (!is_integer(to)) return false;
  // The caller asserts that no unsigned index computation wraps around.
  if (AllowUIntAsIndex::Enabled()) return false;
  bool from_unsigned = from.MatchesCode(DLDataTypeCode::kDLUInt);
  bool to_unsigned = to.MatchesCode(DLDataTypeCode::kDLUInt);
  if (from_unsigned == to_unsigned) return to.bits() < from.bits();
  return to_unsigned || to.bits() <= from.bits();
}

/*!
 * \brief Whether a cast keeps every value of the source type between min_value and max_value.
 * \note The bounds use the infinities of ConstIntBound.
 */
inline bool CastKeepsValue(int64_t min_value, int64_t max_value, const PrimType& from,
                           const PrimType& to) {
  if (!CastCanChangeValue(from, to)) return true;
  if (to.MatchesCode(DLDataTypeCode::kDLBool)) return min_value >= 0 && max_value <= 1;
  bool to_unsigned = to.MatchesCode(DLDataTypeCode::kDLUInt);
  if (to_unsigned && min_value < 0) return false;
  int value_bits = to.bits() - (to_unsigned ? 0 : 1);
  if (value_bits >= 63) {
    // Every int64_t fits. An infinite bound stands for any value of the source type.
    bool finite = min_value != ConstIntBound::kNegInf && max_value != ConstIntBound::kPosInf;
    return finite || (to_unsigned && to.bits() >= from.bits());
  }
  int64_t limit = int64_t{1} << value_bits;
  return max_value < limit && (to_unsigned || min_value >= -limit);
}

}  // namespace sym
}  // namespace tvm
#endif  // TVM_SYM_CAST_HELPERS_H_
