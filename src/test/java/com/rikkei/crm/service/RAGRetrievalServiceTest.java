package com.rikkei.crm.service;

import com.rikkei.crm.model.RAGResponse;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.DisplayName;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.extension.ExtendWith;
import org.mockito.Mock;
import org.mockito.junit.jupiter.MockitoExtension;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.model.Generation;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;

import java.util.Collections;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.*;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.*;

@ExtendWith(MockitoExtension.class)
class RAGRetrievalServiceTest {

    @Mock
    private VectorStore vectorStore;

    @Mock
    private ChatModel chatModel;

    private RAGRetrievalService ragRetrievalService;

    @BeforeEach
    void setUp() {
        ragRetrievalService = new RAGRetrievalService(vectorStore, chatModel, 0.75, 3);
    }

    @Test
    @DisplayName("Should block Out-Of-Domain query (e.g. How to learn Java?) and NOT invoke LLM")
    void testQuery_OutOfDomain_ShortCircuited() {
        String outOfDomainQuery = "Làm thế nào để học Java và Spring Boot?";

        // VectorStore returns empty results (below 0.75 threshold)
        when(vectorStore.similaritySearch(any(SearchRequest.class))).thenReturn(Collections.emptyList());

        RAGResponse response = ragRetrievalService.queryWithDefensiveGuard(outOfDomainQuery);

        assertNotNull(response);
        assertEquals(outOfDomainQuery, response.getQuery());
        assertEquals(RAGRetrievalService.DEFAULT_OUT_OF_DOMAIN_RESPONSE, response.getAnswer());
        assertFalse(response.isGrounded(), "Response should not be grounded in CRM");
        assertFalse(response.isLlmInvoked(), "LLM MUST NOT be invoked to prevent hallucination and cost");
        assertEquals(0, response.getRetrievedDocumentsCount());

        // Verify that LLM was NEVER called
        verify(chatModel, never()).call(any(Prompt.class));
    }

    @Test
    @DisplayName("Should successfully retrieve CRM context and invoke LLM for valid In-Domain query")
    void testQuery_InDomain_Success() {
        String inDomainQuery = "Thời gian đổi trả sản phẩm lỗi nhà sản xuất là bao lâu?";

        Document doc = new Document("doc-1",
                "Sản phẩm lỗi do nhà sản xuất: Đổi mới 1-1 trong vòng 30 ngày kể từ ngày nhận hàng.",
                Map.of("source_file", "chinh-sach-doi-tra.md", "similarity_score", 0.92));

        when(vectorStore.similaritySearch(any(SearchRequest.class))).thenReturn(List.of(doc));

        ChatResponse mockChatResponse = new ChatResponse(List.of(
                new Generation("Thời gian đổi trả cho sản phẩm lỗi do nhà sản xuất là 30 ngày đổi mới 1-1 theo chính sách Rikkei Retail.")
        ));
        when(chatModel.call(any(Prompt.class))).thenReturn(mockChatResponse);

        RAGResponse response = ragRetrievalService.queryWithDefensiveGuard(inDomainQuery);

        assertNotNull(response);
        assertTrue(response.isGrounded());
        assertTrue(response.isLlmInvoked());
        assertEquals(1, response.getRetrievedDocumentsCount());
        assertTrue(response.getSourceFiles().contains("chinh-sach-doi-tra.md"));
        assertTrue(response.getAnswer().contains("30 ngày"));

        // Verify that LLM was called exactly once
        verify(chatModel, times(1)).call(any(Prompt.class));
    }
}
