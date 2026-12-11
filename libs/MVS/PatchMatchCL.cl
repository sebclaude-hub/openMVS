/*
* PatchMatchCL.cl
*
* Copyright (c) 2014-2026 SEACAVE
*
* Author(s):
*
*      cDc <cdc.seacave@gmail.com>
*
*
* This program is free software: you can redistribute it and/or modify
* it under the terms of the GNU Affero General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
* GNU Affero General Public License for more details.
*
* You should have received a copy of the GNU Affero General Public License
* along with this program.  If not, see <http://www.gnu.org/licenses/>.
*
*
* Additional Terms:
*
*      You are required to preserve legal notices and author attributions in
*      that material or in the Appropriate Legal Notices displayed by works
*      containing it.
*/

// OpenCL C 1.2 kernels of the OpenCL PatchMatch backend (PatchMatchCL.cpp), embedded into the
// library at configure time (PatchMatchCL_cl.h) and compiled at runtime by the driver.

// placeholder until the PatchMatch kernels are ported: proves that the embedded source builds
__kernel void Placeholder(__global float* out)
{
	out[get_global_id(0)] = 0.f;
}
