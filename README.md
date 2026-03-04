# SSM — Streaming Speech-to-Speech Model

SSM is an experimental **streaming speech-to-speech reasoning system** designed to process spoken input, perform intermediate reasoning, and produce spoken responses in real time.

The project explores how modern AI systems can move beyond text-only interaction and operate as **continuous multimodal reasoning pipelines**.

## Architecture Overview

The system combines several components into a real-time pipeline:

Speech Input
↓
Streaming ASR (Conformer encoder with CTC pretraining)
↓
Language Reasoning Model
↓
Response Generation
↓
Streaming Text-to-Speech

This architecture enables **low-latency spoken interaction** while maintaining reasoning capabilities typically found in text-based LLM systems.

## Components

### ASR

Streaming speech recognition using a Conformer encoder (~98M parameters) trained with CTC objectives for real-time transcription.

### LM

Reasoning layer that processes transcribed text and generates intermediate responses or actions.

### TTS

Streaming text-to-speech module used to synthesize responses back into audio.

### Pipeline

Orchestrates all modules into a continuous speech-to-speech system.

### Training

Scripts and configurations for training acoustic models and fine-tuning components.

### Serving

Infrastructure for running the system in real-time environments.

## Goal

The goal of SSM is to explore **end-to-end speech reasoning systems** where AI can listen, reason, and respond without relying solely on text interfaces.

This repository serves as an experimental platform for studying streaming multimodal AI systems and real-time reasoning pipelines.
