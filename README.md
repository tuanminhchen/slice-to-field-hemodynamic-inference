# Slice-to-Field Hemodynamic Inference
# Slice-to-Field Hemodynamic Inference

## Overview
We study whether sparse slice-based observations can reconstruct full-field hemodynamic states.

## Problem Formulation
ℛ: (O_slice, O_p) → U

## Pipeline
CFD → Observation → Learning → Reconstruction

## Key Result
Structured propagation outperforms pointwise mapping.

## Quick Start

```bash
python experiments/train_mlp.py
python experiments/train_graph.py
