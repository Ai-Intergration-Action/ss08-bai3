package com.rikkei.crm.service;

import com.rikkei.crm.model.RAGResponse;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.ai.chat.client.ChatClient;
import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import org.springframework.util.StringUtils;

import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.stream.Collectors;

/**
 * Service implementing Defensive RAG Retrieval & Anti-Hallucination Gatekeeping:
 * - Dynamically configured similarity threshold (e.g. 0.75)
 * - Strict Top-K limit (e.g. 3) to prevent context window bloat
 * - Short-circuit Fast-fail: If no document satisfies the threshold, NEVER call LLM.
 *   Instantly return enterprise fallback message.
 *
 * @author Pham Huynh Tien Dat (PTIT-HCM-043)
 */
@Service
public class RAGRetrievalService {

    private static final Logger log = LoggerFactory.getLogger(RAGRetrievalService.class);

    public static final String DEFAULT_OUT_OF_DOMAIN_RESPONSE =
            "Xin lỗi, thông tin bạn tìm kiếm không nằm trong tài liệu quy chế của chúng tôi.";

    private static final String GROUNDED_SYSTEM_PROMPT = """
            Bạn là Trợ lý AI chuyên trách giải đáp thắc mắc khách hàng của Rikkei Retail Group.
            Nguyên tắc phản hồi bắt buộc:
            1. CHỈ sử dụng thông tin được cung cấp trong phần [NGỮ CẢNH] dưới đây để trả lời.
            2. TUYỆT ĐỐI KHÔNG tự suy diễn, phỏng đoán hoặc bịa đặt thông tin không có trong tài liệu.
            3. Trả lời rõ ràng, lịch sự, chuẩn mực ngôn phong CSKH chuyên nghiệp.
            
            [NGỮ CẢNH TÀI LIỆU]:
            {context}
            """;

    private final VectorStore vectorStore;
    private final ChatClient chatClient;
    private final double similarityThreshold;
    private final int topK;

    public RAGRetrievalService(
            VectorStore vectorStore,
            ChatModel chatModel,
            @Value("${rag.similarity-threshold:0.75}") double similarityThreshold,
            @Value("${rag.top-k:3}") int topK) {
        this.vectorStore = Objects.requireNonNull(vectorStore, "VectorStore must not be null");
        this.chatClient = ChatClient.builder(chatModel).build();
        this.similarityThreshold = similarityThreshold;
        this.topK = topK;

        log.info("RAGRetrievalService initialized with [similarityThreshold={}, topK={}]",
                similarityThreshold, topK);
    }

    /**
     * Executes defensive RAG query with pre-retrieval validation and similarity gating.
     *
     * @param userQuery The query from customer
     * @return RAGResponse containing answer, grounding status, and retrieval metrics
     */
    public RAGResponse queryWithDefensiveGuard(String userQuery) {
        long startTime = System.currentTimeMillis();
        log.info(">>> Received user query for Defensive RAG: [{}]", userQuery);

        // 1. Input Validation Guard
        if (!StringUtils.hasText(userQuery)) {
            log.warn("Rejected empty query");
            return RAGResponse.builder()
                    .query(userQuery)
                    .answer(DEFAULT_OUT_OF_DOMAIN_RESPONSE)
                    .isGrounded(false)
                    .llmInvoked(false)
                    .retrievedDocumentsCount(0)
                    .highestSimilarityScore(0.0)
                    .sourceFiles(Collections.emptyList())
                    .executionTimeMs(System.currentTimeMillis() - startTime)
                    .build();
        }

        try {
            // 2. Vector Similarity Search with strict Top-K and Threshold
            SearchRequest searchRequest = SearchRequest.query(userQuery)
                    .withTopK(this.topK)
                    .withSimilarityThreshold(this.similarityThreshold);

            List<Document> matchedDocuments = this.vectorStore.similaritySearch(searchRequest);

            // Double Defense-in-Depth Filtering (Ensure strictly score >= threshold)
            List<Document> validDocuments = matchedDocuments != null ? matchedDocuments.stream()
                    .filter(doc -> {
                        Object scoreObj = doc.getMetadata().get("distance");
                        if (scoreObj == null) scoreObj = doc.getMetadata().get("similarity_score");
                        if (scoreObj instanceof Number score) {
                            return score.doubleValue() >= this.similarityThreshold;
                        }
                        return true; // Keep if filtered by VectorStore SearchRequest
                    })
                    .limit(this.topK)
                    .toList() : Collections.emptyList();

            // 3. Anti-Hallucination Short-Circuit (Fast-Fail)
            if (validDocuments.isEmpty()) {
                long elapsed = System.currentTimeMillis() - startTime;
                log.warn("🛡️ [DEFENSE GATE TRIGGERED] Query [{}] has no documents satisfying similarityThreshold ({}). SHORT-CIRCUITING: LLM will NOT be invoked. Elapsed: {}ms",
                        userQuery, this.similarityThreshold, elapsed);

                return RAGResponse.builder()
                        .query(userQuery)
                        .answer(DEFAULT_OUT_OF_DOMAIN_RESPONSE)
                        .isGrounded(false)
                        .llmInvoked(false)
                        .retrievedDocumentsCount(0)
                        .highestSimilarityScore(0.0)
                        .sourceFiles(Collections.emptyList())
                        .executionTimeMs(elapsed)
                        .build();
            }

            // 4. Grounded Context Construction
            log.info("Found {} relevant document chunk(s) above threshold {}. Proceeding to LLM generation.",
                    validDocuments.size(), this.similarityThreshold);

            String contextText = validDocuments.stream()
                    .map(doc -> {
                        String source = (String) doc.getMetadata().getOrDefault("source_file", "Tài liệu CRM");
                        return String.format("[Nguồn: %s]\n%s", source, doc.getText());
                    })
                    .collect(Collectors.joining("\n\n---\n\n"));

            List<String> sourceFiles = validDocuments.stream()
                    .map(doc -> (String) doc.getMetadata().getOrDefault("source_file", "crm-doc.md"))
                    .distinct()
                    .toList();

            // 5. Invoke LLM with Grounded System Prompt
            log.info("Invoking LLM with grounded prompt context...");
            String generatedAnswer = this.chatClient.prompt()
                    .system(s -> s.text(GROUNDED_SYSTEM_PROMPT).param("context", contextText))
                    .user(userQuery)
                    .call()
                    .content();

            long elapsed = System.currentTimeMillis() - startTime;
            log.info("<<< LLM answered grounded query in {} ms. Sources: {}", elapsed, sourceFiles);

            return RAGResponse.builder()
                    .query(userQuery)
                    .answer(generatedAnswer)
                    .isGrounded(true)
                    .llmInvoked(true)
                    .retrievedDocumentsCount(validDocuments.size())
                    .highestSimilarityScore(1.0)
                    .sourceFiles(sourceFiles)
                    .executionTimeMs(elapsed)
                    .build();

        } catch (Exception e) {
            log.error("Error during Defensive RAG retrieval: {}", e.getMessage(), e);
            return RAGResponse.builder()
                    .query(userQuery)
                    .answer(DEFAULT_OUT_OF_DOMAIN_RESPONSE)
                    .isGrounded(false)
                    .llmInvoked(false)
                    .retrievedDocumentsCount(0)
                    .highestSimilarityScore(0.0)
                    .sourceFiles(Collections.emptyList())
                    .executionTimeMs(System.currentTimeMillis() - startTime)
                    .build();
        }
    }
}
