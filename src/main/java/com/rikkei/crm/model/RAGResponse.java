package com.rikkei.crm.model;

import lombok.Builder;
import lombok.Data;

import java.util.List;

/**
 * Response model encapsulation for Defensive RAG Retrieval.
 */
@Data
@Builder
public class RAGResponse {
    private String query;
    private String answer;
    private boolean isGrounded;          // True if answered based on CRM context, false if blocked/OOD
    private boolean llmInvoked;          // False if short-circuited early to save tokens and prevent hallucination
    private int retrievedDocumentsCount;
    private double highestSimilarityScore;
    private List<String> sourceFiles;
    private long executionTimeMs;
}
