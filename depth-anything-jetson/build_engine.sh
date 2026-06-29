#!/bin/bash
trtexec --onnx=model.onnx \
        --saveEngine=depth_anything_v2.engine \
        --fp16 \
        --shapes=pixel_values:1x3x518x518
