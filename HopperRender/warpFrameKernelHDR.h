#pragma once
const char* warpFrameKernelHDR = R"CLC(
unsigned short apply_levelsY(float value, float black_level, float white_level) {
    return fmax(fmin((value - black_level) / (white_level - black_level) * 65535.0f, 65535.0f), 0.0f);
}

unsigned short apply_levelsUV(float value, float white_level) {
    return fmax(fmin((value - 32768.0f) / white_level * 65535.0f + 32768.0f, 65535.0f), 0.0f);
}

// Helper function to mirror the coordinate if it is outside the bounds
int mirrorCoordinate(int pos, int dim) {
    int res = pos;
    if (pos >= dim - 1) {
        res = pos - ((pos - (dim - 2)) * 2);
    } else if (pos < 1) {
        res = -pos + 1;
    }
    return min(max(res, 1), dim - 2);
}

// Generates a color representation of the flow
unsigned short visualizeFlow(const short offsetX, const short offsetY, const unsigned short currPixel, const int channel, const int resImpact) {
    // Used for color output
    struct RGB {
        unsigned char r, g, b;
    };
    struct RGB rgb;

    // Prevent random colors when there is no flow
    if (abs(offsetX) < 1.0f && abs(offsetY) < 1.0f) {
        rgb.r = 0;
        rgb.g = 0;
        rgb.b = 0;
    } else {
        // Calculate the angle in radians
        const float angle_rad = atan2((float)offsetY, (float)offsetX);

        // Convert radians to degrees
        float angle_deg = angle_rad * (180.0f / M_PI_F);

        // Ensure the angle is positive
        if (angle_deg < 0) {
            angle_deg += 360.0f;
        }

        // Normalize the angle to the range [0, 360]
        angle_deg = fmod(angle_deg, 360.0f);
        if (angle_deg < 0) {
            angle_deg += 360.0f;
        }

        // Map the angle to the hue value in the HSV model
        const float hue = angle_deg / 360.0f;

        // Convert HSV to RGB
        const int h_i = (int)(hue * 6.0f);
        const float f = hue * 6.0f - h_i;
        const float q = 1.0f - f;

        switch (h_i % 6) {
            case 0:
                rgb.r = 255;
                rgb.g = (unsigned char)(f * 255.0f);
                rgb.b = 0;
                break;  // Red - Yellow
            case 1:
                rgb.r = (unsigned char)(q * 255.0f);
                rgb.g = 255;
                rgb.b = 0;
                break;  // Yellow - Green
            case 2:
                rgb.r = 0;
                rgb.g = 255;
                rgb.b = (unsigned char)(f * 255.0f);
                break;  // Green - Cyan
            case 3:
                rgb.r = 0;
                rgb.g = (unsigned char)(q * 255.0f);
                rgb.b = 255;
                break;  // Cyan - Blue
            case 4:
                rgb.r = (unsigned char)(f * 255.0f);
                rgb.g = 0;
                rgb.b = 255;
                break;  // Blue - Magenta
            case 5:
                rgb.r = 255;
                rgb.g = 0;
                rgb.b = (unsigned char)(q * 255.0f);
                break;  // Magenta - Red
            default:
                rgb.r = 0;
                rgb.g = 0;
                rgb.b = 0;
                break;
        }

        // Adjust the color intensity based on the flow magnitude
        rgb.r = fmax(fmin((float)rgb.r / 255.0f * (abs(offsetX) + abs(offsetY)) * (float)resImpact, 255.0f), 0.0f);
        rgb.g = fmax(fmin((float)rgb.g / 255.0f * abs(offsetY) * 2.0f * (float)resImpact, 255.0f), 0.0f);
        rgb.b = fmax(fmin((float)rgb.b / 255.0f * (abs(offsetX) + abs(offsetY)) * (float)resImpact, 255.0f), 0.0f);
    }

    // Convert the RGB flow to YUV and return the appropriate channel
    if (channel == 0) { // Y Channel
        return ((unsigned short)fmax(fmin(rgb.r * 0.299f + rgb.g * 0.587f + rgb.b * 0.114f, 255.0f), 0.0f) << 7) + (currPixel >> 1);
    } else if (channel == 1) { // U Channel
        return (unsigned short)fmax(fmin(rgb.r * -0.168736f + rgb.g * -0.331264f + rgb.b * 0.5f + 128.0f, 255.0f), 0.0f) << 8;
    } else { // V Channel
        return (unsigned short)fmax(fmin(rgb.r * 0.5f + rgb.g * -0.418688f + rgb.b * -0.081312f + 128.0f, 255.0f), 0.0f) << 8;
    }
}

// Bilinear sampling of luma or interleaved UV, keeping U and V separate.
static inline float sampleFractional(__global const unsigned short* src, float x, float y, int w, int h, int stride, int cz, int channel) {
    const int step = cz ? 2 : 1;
    const int pw = w / step;
    const int ph = h >> cz;
    x = clamp(x / step, 0.0f, (float)(pw - 1));
    y = clamp(y, 0.0f, (float)(ph - 1));
    const int ix = (int)floor(x), iy = (int)floor(y);
    const int nx = min(ix + 1, pw - 1), ny = min(iy + 1, ph - 1);
    const int base = cz * h * stride + channel;
    const float a = mix((float)src[base + iy * stride + ix * step], (float)src[base + iy * stride + nx * step], x - ix);
    const float b = mix((float)src[base + ny * stride + ix * step], (float)src[base + ny * stride + nx * step], x - ix);
    return mix(a, b, y - iy);
}

// V11: detect stationary bright glyph strokes using contrast in both endpoints.
// Evaluate the same luma mask for both NV12/P010 chroma components.
static inline float overlayStroke(__global const unsigned short* a, __global const unsigned short* b,
 int x,int y,int w,int h,int stride){
 x=clamp(x,0,w-1);y=clamp(y,0,h-1);
 const float norm=256.0f;
 const int p=y*stride+x;
 const float av=(float)a[p]/norm,bv=(float)b[p]/norm;
 const float bright=smoothstep(75.0f,145.0f,fmin(av,bv));
 const float stable=1.0f-smoothstep(6.0f,24.0f,fabs(av-bv));
 if(bright*stable<0.02f)return 0.0f;
 const int l=y*stride+max(x-2,0),r=y*stride+min(x+2,w-1);
 const int u=max(y-2,0)*stride+x,d=min(y+2,h-1)*stride+x;
 const float amin=fmin(fmin((float)a[l],(float)a[r]),fmin((float)a[u],(float)a[d]))/norm;
 const float bmin=fmin(fmin((float)b[l],(float)b[r]),fmin((float)b[u],(float)b[d]))/norm;
 return bright*stable*smoothstep(12.0f,48.0f,fmin(av-amin,bv-bmin));
}
static inline float overlayNeighborhood(__global const unsigned short* a,__global const unsigned short* b,
 int x,int y,int w,int h,int stride){
 float m=0.0f;
 // Dense core covers the 2x2 chroma cell and a thin outline.
 for(int j=-1;j<=2;j++)for(int i=-1;i<=2;i++)
   m=fmax(m,overlayStroke(a,b,x+i,y+j,w,h,stride));
 if(m>=0.98f)return 1.0f;
 // Feather only a few pixels beyond the glyph; never hold the entire band.
 for(int j=-4;j<=4;j+=4)for(int i=-4;i<=4;i+=4)
   m=fmax(m,0.55f*overlayStroke(a,b,x+i,y+j,w,h,stride));
 return m;
}
// Kernel that warps a frame according to the offset array
__kernel void warpFrameKernel(__global const unsigned short* sourceFrame12, __global const unsigned short* sourceFrame21,
                              __global const short* offsetArray, __global unsigned short* outputFrame, 
                              const float frameScalar12, const float frameScalar21, const int lowDimY, const int lowDimX, 
                              const int dimY, const int dimX, const int inputStride, const int outputStride, const int resolutionScalar, const int frameOutputMode, 
                              const float black_level, const float white_level, const int cz, const int artifactMaskLevel, const int artifactEdgeProtection, const int subpixelEnabled, const int imageSharpness, const int comparisonMode) {
    // Current entry to be computed by the thread
    const int cx = get_global_id(0);
    const int cy = get_global_id(1);
    const int verticalOffset = dimY >> 2;
    int adjCx = cx;
    int adjCy = cy;

    if (cy >= (dimY >> cz) || cx >= dimX) {
        return;
    }
    
    // SideBySide1 (Left side)
    if (frameOutputMode == 5 && cx < (dimX >> 1)) {
        outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = sourceFrame12[cz * dimY * inputStride + cy * inputStride + cx];
        return;
    } else if (frameOutputMode == 6) { // SideBySide2
        const bool isInLeftSide = cy >= (verticalOffset >> cz) && cy < ((verticalOffset >> cz) + (dimY >> (1 + cz))) && cx < (dimX >> 1);
        const bool isInRightSide = cy >= (verticalOffset >> cz) && cy < ((verticalOffset >> cz) + (dimY >> (1 + cz))) && cx >= (dimX >> 1) && cx < dimX;
    
        if (isInLeftSide) { // Place the source frame in the left side of the output frame
            outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = sourceFrame12[cz * dimY * inputStride + ((cy - (verticalOffset >> cz)) << 1) * inputStride + (cx << 1) + (cz ? (cx & 1) : 0)];
            return;
        } else if (isInRightSide) { // Place the warped frame in the right side of the output frame
            adjCx = (cx - (dimX >> 1)) << 1;
            adjCy = (cy - (verticalOffset >> cz)) << 1;
        } else { // Fill the surrounding area with black
            outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = cz ? 32768 : 0;
            return;
        }
    }

    // BlendedFrameNoWarp: linearly blend the two source frames together without any motion based warping
    if (frameOutputMode == 7) {
        unsigned short blendedValue = (float)sourceFrame12[cz * dimY * inputStride + cy * inputStride + cx] * frameScalar21 + 
                                      (float)sourceFrame21[cz * dimY * inputStride + cy * inputStride + cx] * frameScalar12;
        outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = cz ? apply_levelsUV(blendedValue, white_level) : apply_levelsY(blendedValue, black_level, white_level);
        return;
    }

    // Get the current flow values
    const int scaledCx = cz ? (adjCx >> resolutionScalar) & ~1 : (adjCx >> resolutionScalar);  // The X-Index of the current thread in the offset array
    const int scaledCy = cz ? (adjCy >> resolutionScalar) << 1 : (adjCy >> resolutionScalar);  // The Y-Index of the current thread in the offset array
    const int offsetX12 = offsetArray[scaledCy * lowDimX + scaledCx];
    const int offsetY12 = offsetArray[lowDimY * lowDimX + scaledCy * lowDimX + scaledCx];
    const int offsetX21 = offsetArray[min(max(scaledCy - (offsetY12 >> resolutionScalar), 0), lowDimY - 1) * lowDimX + min(max(scaledCx - (offsetX12 >> resolutionScalar), 0), lowDimX - 1)];
    const int offsetY21 = offsetArray[lowDimY * lowDimX + min(max(scaledCy - (offsetY12 >> resolutionScalar), 0), lowDimY - 1) * lowDimX + min(max(scaledCx - (offsetX12 >> resolutionScalar), 0), lowDimX - 1)];

    // GreyFlow
    if (frameOutputMode == 4) {
        outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = cz ? 32768 : min((abs(offsetX12) + abs(offsetY12)) << 10, 65535u);
        return;
    }

    // Get the new pixel position
    const int newCx12 = mirrorCoordinate(adjCx + (int)round((float)(offsetX12) * frameScalar12), dimX);
    const int newCy12 = mirrorCoordinate(adjCy + (int)round((float)(offsetY12) * frameScalar12 * (cz ? 0.5f : 1.0f)), cz ? (dimY >> 1) : dimY);
    const int newCx21 = mirrorCoordinate(adjCx - (int)round((float)(offsetX21) * frameScalar21), dimX);
    const int newCy21 = mirrorCoordinate(adjCy - (int)round((float)(offsetY21) * frameScalar21 * (cz ? 0.5f : 1.0f)), cz ? (dimY >> 1) : dimY);

    if (frameOutputMode == 0) { // WarpedFrame12
        outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = sourceFrame12[cz * dimY * inputStride + newCy12 * inputStride + (newCx12 & (cz ? ~1 : ~0)) + (cx & (cz ? 1 : 0))];
    } else if (frameOutputMode == 1) { // WarpedFrame21
        outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = sourceFrame21[cz * dimY * inputStride + newCy21 * inputStride + (newCx21 & (cz ? ~1 : ~0)) + (cx & (cz ? 1 : 0))];
    } else { // BlendedFrame
        unsigned short blendedValue = (float)sourceFrame12[cz * dimY * inputStride + newCy12 * inputStride + (newCx12 & (cz ? ~1 : ~0)) + (cx & (cz ? 1 : 0))] * frameScalar21 + 
                                      (float)sourceFrame21[cz * dimY * inputStride + newCy21 * inputStride + (newCx21 & (cz ? ~1 : ~0)) + (cx & (cz ? 1 : 0))] * frameScalar12;
        const unsigned short originalValue = blendedValue;
        const bool compare = comparisonMode != 0 && frameOutputMode == 2;
        const bool enhance = !compare || comparisonMode != 1 || cx >= (dimX / 2);
        // Optional fractional sampling avoids integer rounding of intermediate positions.
        if (enhance && subpixelEnabled && (frameOutputMode == 2 || frameOutputMode == 5 || frameOutputMode == 6)) {
            const int channel = cz ? (adjCx & 1) : 0;
            const float px = (float)(cz ? (adjCx & ~1) : adjCx);
            const float py = (float)adjCy;
            const float ys = cz ? 0.5f : 1.0f;
            const float a = sampleFractional(sourceFrame12, px + offsetX12 * frameScalar12, py + offsetY12 * frameScalar12 * ys, dimX, dimY, inputStride, cz, channel);
            const float b = sampleFractional(sourceFrame21, px - offsetX21 * frameScalar21, py - offsetY21 * frameScalar21 * ys, dimX, dimY, inputStride, cz, channel);
            blendedValue = (unsigned short)clamp(a * frameScalar21 + b * frameScalar12, 0.0f, 65535.0f);
        }
        // Bounded luma detail enhancement (not AMD CAS); chroma is unchanged.
        if (enhance && !cz && imageSharpness > 0 && (frameOutputMode == 2 || frameOutputMode == 5 || frameOutputMode == 6)) {
            const int p = newCy12 * inputStride + newCx12;
            const int q = newCy21 * inputStride + newCx21;
            const float ca = (float)sourceFrame12[p], cb = (float)sourceFrame21[q];
            const float na = ((float)sourceFrame12[p - 1] + sourceFrame12[p + 1] + sourceFrame12[p - inputStride] + sourceFrame12[p + inputStride]) * 0.25f;
            const float nb = ((float)sourceFrame21[q - 1] + sourceFrame21[q + 1] + sourceFrame21[q - inputStride] + sourceFrame21[q + inputStride]) * 0.25f;
            const float limit = 65535.0f * 0.025f;
            const float detail = clamp((ca - na) * frameScalar21 + (cb - nb) * frameScalar12, -limit, limit);
            blendedValue = (unsigned short)clamp((float)blendedValue + detail * (0.25f * imageSharpness), 0.0f, 65535.0f);
        }
        // Adaptive artifact masking: preserve stationary high-contrast detail and
        // reduce warping where the two motion-compensated samples disagree.
        // Use luma for both planes so chroma follows the same confidence rule.
        if (enhance && artifactMaskLevel > 0 && (frameOutputMode == 2 || frameOutputMode == 5 || frameOutputMode == 6)) {
            const int lx = adjCx & ~1;
            const int ly = cz ? min(adjCy * 2, dimY - 1) : (adjCy & ~1);
            const int left = max(lx - 1, 0);
            const int right = min(lx + 1, dimX - 1);
            const int top = max(ly - 1, 0);
            const int bottom = min(ly + 1, dimY - 1);
            const float norm = 256.0f;
            const int center = ly * inputStride + lx;
            const float a = (float)sourceFrame12[center];
            const float b = (float)sourceFrame21[center];
            const float edgeA = fmax(fabs((float)sourceFrame12[ly * inputStride + right] - sourceFrame12[ly * inputStride + left]),
                                     fabs((float)sourceFrame12[bottom * inputStride + lx] - sourceFrame12[top * inputStride + lx])) / norm;
            const float edgeB = fmax(fabs((float)sourceFrame21[ly * inputStride + right] - sourceFrame21[ly * inputStride + left]),
                                     fabs((float)sourceFrame21[bottom * inputStride + lx] - sourceFrame21[top * inputStride + lx])) / norm;
            const float stationary = 1.0f - smoothstep(3.0f, 14.0f, fabs(a - b) / norm);
            const float edge = smoothstep(16.0f, 55.0f, fmin(edgeA, edgeB));
            const int wx12 = mirrorCoordinate(lx + (int)round((float)offsetX12 * frameScalar12), dimX);
            const int wy12 = mirrorCoordinate(ly + (int)round((float)offsetY12 * frameScalar12), dimY);
            const int wx21 = mirrorCoordinate(lx - (int)round((float)offsetX21 * frameScalar21), dimX);
            const int wy21 = mirrorCoordinate(ly - (int)round((float)offsetY21 * frameScalar21), dimY);
            const float mismatch = fabs((float)sourceFrame12[wy12 * inputStride + wx12] -
                                        (float)sourceFrame21[wy21 * inputStride + wx21]) / norm;
            const float disagreement = smoothstep(18.0f, 65.0f, mismatch);
            // Search regions only limit detection cost; they never create a fixed hold.
            const float nx = (float)lx / (float)dimX;
            const float ny = (float)ly / (float)dimY;
            const bool candidate = (ny > 0.60f && nx > 0.03f && nx < 0.97f) ||
                                   (ny < 0.28f && (nx > 0.70f || nx < 0.30f));
            float overlay=0.0f;
            if(artifactEdgeProtection && candidate){
                overlay=overlayNeighborhood(sourceFrame12,sourceFrame21,lx,ly,dimX,dimY,inputStride);
                // Also suppress displaced copies of stationary glyphs sampled by warping.
                if(overlay<0.98f && (abs(offsetX12)+abs(offsetY12)+abs(offsetX21)+abs(offsetY21)>2)){
                    overlay=fmax(overlay,overlayNeighborhood(sourceFrame12,sourceFrame21,wx12,wy12,dimX,dimY,inputStride));
                    if(overlay<0.98f)
                        overlay=fmax(overlay,overlayNeighborhood(sourceFrame12,sourceFrame21,wx21,wy21,dimX,dimY,inputStride));
                }
            }
            const float strength = (float)artifactMaskLevel * 0.5f;
            // Avoid holding unrelated moving scenery simply due to disagreement.
            const float mask = clamp(strength * overlay,0.0f,1.0f);
            const int unwarped = cz * dimY * inputStride + adjCy * inputStride + adjCx;
            const float fallback = frameScalar21 >= frameScalar12 ? (float)sourceFrame12[unwarped] : (float)sourceFrame21[unwarped];
            blendedValue = (unsigned short)mix((float)blendedValue, fallback, mask);
        }
        if (compare && comparisonMode == 2) {
            // Amplified absolute luma difference; chroma neutral for diagnostic clarity.
            outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = cz ? 32768 : (unsigned short)clamp(fabs((float)blendedValue - (float)originalValue) * 8.0f, 0.0f, 65535.0f);
            return;
        }
        if (compare && comparisonMode == 1 && abs(cx - dimX / 2) < 2) {
            outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = cz ? 32768 : 65535.0f;
            return;
        }
        if (compare && comparisonMode == 3) {
            // Visible test pattern proves the new kernel and setting are active.
            if (cx < dimX / 8 && cy < (dimY >> cz) / 8) {
                outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = cz ? 32768 : (((cx / 16 + cy / 16) & 1) ? 65535.0f : 0);
                return;
            }
        }
        if (frameOutputMode == 3) { // HSVFlow
            blendedValue = visualizeFlow(-offsetX12, -offsetY12, blendedValue, cz + (cx & (cz ? 1 : 0)), resolutionScalar <= 2 ? 4 : 1);
        }
        outputFrame[cz * dimY * outputStride + cy * outputStride + cx] = cz ? apply_levelsUV(blendedValue, white_level) : apply_levelsY(blendedValue, black_level, white_level);
    }
}
)CLC";