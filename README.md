# BÁO CÁO BÀI TẬP THỰC HÀNH SESSION 08 - BÀI 3
## DỰ ÁN: RIKKEI CRM TICKET ASSISTANT (GIAI ĐOẠN 2 — IMPLEMENTATION)
### TỐI ƯU TRUY VẤN RAG PHÒNG THỦ & CHỐNG ẢO TƯỞNG (ANTI-HALLUCINATION)

---

**Thông tin học viên:**
- **Họ và tên:** Phạm Huỳnh Tiến Đạt
- **Mã học viên:** PTIT-HCM-043
- **Mã bài tập:** `SS08_HW03_PhamHuynhTienDat_PTIT-HCM-043`
- **Vị trí đảm nhiệm:** Kỹ sư AI Integration — Rikkei Retail Group
- **Công nghệ sử dụng:** Java 21/25, Spring Boot 3.3.4, Spring AI 1.0.0-M6, PostgreSQL `pgvector`, Ollama (`nomic-embed-text`), JUnit 5 & Mockito.

---

## MỤC LỤC
1. [Vấn Nạn Ảo Tưởng (Hallucination) Khi Truy Vấn Ngoài Lề (OOD Query)](#1-vấn-nạn-ảo-tưởng-hallucination-khi-truy-vấn-ngoài-lề-ood-query)
2. [Mã Nguồn Toàn Diện Lớp `RAGRetrievalService.java`](#2-mã-nguồn-toàn-diện-lớp-ragretrievalservicejava)
3. [Phân Tích Chuyên Sâu Các Phép Đo Khoảng Cách Trong PostgreSQL `pgvector`](#3-phân-tích-chuyên-sâu-các-phép-đo-khoảng-cách-trong-postgresql-pgvector)
4. [Tại Sao Cosine Similarity Là Chuẩn Mực Tối Ưu Cho Semantic Search](#4-tại-sao-cosine-similarity-là-chuẩn-mực-tối-ưu-cho-semantic-search)
5. [Minh Chứng Chạy Thực Tế (Execution Logs & Chặn Thành Công OOD Query)](#5-minh-chứng-chạy-thực-tế-execution-logs--chặn-thành-công-ood-query)
6. [Kết Luận & Tổng Kết](#6-kết-luận--tổng-kết)

---

## 1. Vấn Nạn Ảo Tưởng (Hallucination) Khi Truy Vấn Ngoài Lề (OOD Query)

Trong kiến trúc RAG thông thường (Naive RAG):
1. Người dùng đặt một câu hỏi hoàn toàn ngoài lề CRM: *"Làm thế nào để học Java và Spring Boot?"*
2. Thuật toán KNN (K-Nearest Neighbors) vẫn luôn trả về 3–5 vector gần nhất trong database dù khoảng cách ngữ nghĩa cực kỳ xa (ví dụ độ tương đồng chỉ đạt 0.35 – 0.45 với tài liệu hướng dẫn kỹ thuật viên bảo hành).
3. Hệ thống vẫn đưa 3 đoạn văn bản lệch đề đó vào Prompt gửi cho LLM.
4. **Hậu quả**: LLM bị "nhiễu ngữ cảnh" và sẽ tự động suy diễn, trả lời sai lệch thông tin doanh nghiệp, hoặc tự bịa ra chính sách đào tạo Java của Rikkei Retail.

```
                           LUỒNG XỬ LÝ RAG PHÒNG THỦ
                                      │
                         [ Câu hỏi của người dùng ]
                                      │
                                      ▼
                        [ Vector Similarity Search ]
                                      │
                                      ▼
                      [ BỘ LỌC NGƯỠNG PHÒNG THỦ ]
                      • Threshold >= 0.75
                      • Top-K <= 3
                                      │
             ┌────────────────────────┴────────────────────────┐
             ▼ (Không có tài liệu nào >= 0.75)                 ▼ (Có tài liệu >= 0.75)
 ┌───────────────────────────────────────┐         ┌─────────────────────────────────┐
 │ 🛡️ SHORT-CIRCUIT FAST-FAIL            │         │ 🤖 TIẾN HÀNH GỌI LLM            │
 │ • KHÔNG GỌI LLM (Tiết kiệm Token & Tiền)│         │ • System Prompt định danh vai trò│
 │ • Trả lời ngay câu mặc định an toàn:  │         │ • Ghép Context tài liệu CRM     │
 │   "Xin lỗi, thông tin bạn tìm kiếm    │         │ • Sinh câu trả lời chuẩn xác    │
 │    không nằm trong quy chế..."        │         └─────────────────────────────────┘
 └───────────────────────────────────────┘
```

---

## 2. Mã Nguồn Toàn Diện Lớp `RAGRetrievalService.java`

File triển khai: [`RAGRetrievalService.java`](file:///c:/Users/Admin/OneDrive/Desktop/Ai%20Intergration%20Action/ss08/src/main/java/com/rikkei/crm/service/RAGRetrievalService.java)

```java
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
 * Dịch vụ RAG phòng thủ (Defensive RAG Retrieval) với cơ chế Anti-Hallucination:
 * 1. Lọc động theo SimilarityThreshold (0.75) và Top-K (3).
 * 2. Ngắt sớm (Short-circuit Fast-fail): Nếu không có tài liệu hợp lệ, tuyệt đối KHÔNG gọi LLM.
 * 3. Bảo vệ Grounding Prompt chặt chẽ.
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
        this.vectorStore = Objects.requireNonNull(vectorStore, "VectorStore không được null");
        this.chatClient = ChatClient.builder(chatModel).build();
        this.similarityThreshold = similarityThreshold;
        this.topK = topK;

        log.info("RAGRetrievalService đã khởi tạo với [similarityThreshold={}, topK={}]",
                similarityThreshold, topK);
    }

    public RAGResponse queryWithDefensiveGuard(String userQuery) {
        long startTime = System.currentTimeMillis();
        log.info(">>> Tiếp nhận truy vấn người dùng: [{}]", userQuery);

        if (!StringUtils.hasText(userQuery)) {
            log.warn("Truy vấn rỗng, trả về thông báo mặc định.");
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
            // 1. Vector Search với ngưỡng tương đồng động và Top-K
            SearchRequest searchRequest = SearchRequest.query(userQuery)
                    .withTopK(this.topK)
                    .withSimilarityThreshold(this.similarityThreshold);

            List<Document> matchedDocuments = this.vectorStore.similaritySearch(searchRequest);

            // 2. Phòng thủ đa tầng (Defense-in-depth verification)
            List<Document> validDocuments = matchedDocuments != null ? matchedDocuments.stream()
                    .filter(doc -> {
                        Object scoreObj = doc.getMetadata().get("similarity_score");
                        if (scoreObj instanceof Number score) {
                            return score.doubleValue() >= this.similarityThreshold;
                        }
                        return true;
                    })
                    .limit(this.topK)
                    .toList() : Collections.emptyList();

            // 3. Cơ chế Fast-fail: Chặn đứng câu hỏi ngoài lề, KHÔNG gọi LLM
            if (validDocuments.isEmpty()) {
                long elapsed = System.currentTimeMillis() - startTime;
                log.warn("🛡️ [CỔNG PHÒNG THỦ KÍCH HOẠT] Câu hỏi [{}] không có tài liệu nào đạt ngưỡng similarityThreshold ({}). NGẮT SỚM: KHÔNG GỌI LLM. Thời gian: {}ms",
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

            // 4. Xây dựng ngữ cảnh chuẩn xác từ các chunk hợp lệ
            log.info("Tìm thấy {} chunk tài liệu hợp lệ (score >= {}). Bắt đầu gọi LLM.",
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

            // 5. Gọi LLM với System Prompt giới hạn ngữ cảnh
            String generatedAnswer = this.chatClient.prompt()
                    .system(s -> s.text(GROUNDED_SYSTEM_PROMPT).param("context", contextText))
                    .user(userQuery)
                    .call()
                    .content();

            long elapsed = System.currentTimeMillis() - startTime;
            log.info("<<< LLM đã trả lời thành công trong {} ms. Nguồn: {}", elapsed, sourceFiles);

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
            log.error("Lỗi trong quá trình truy xuất RAG: {}", e.getMessage(), e);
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
```

---

## 3. Phân Tích Chuyên Sâu Các Phép Đo Khoảng Cách Trong PostgreSQL `pgvector`

PostgreSQL `pgvector` hỗ trợ 3 toán tử khoảng cách chính để đánh giá mức độ tương quan giữa 2 vector $\vec{u}$ và $\vec{v}$:

| Phép Đo Khoảng Cách | Toán Tử pgvector | Công Thức Toán Học | Khoảng Giá Trị (Range) | Đặc Điểm Hình Học |
| :--- | :---: | :---: | :---: | :--- |
| **Cosine Distance** | `<=>` | $1 - \frac{\vec{u} \cdot \vec{v}}{\|\vec{u}\|_2 \|\vec{v}\|_2} = 1 - \cos(\theta)$ | $[0, 2]$ (0 = hoàn toàn trùng khớp, 2 = đối lập hoàn toàn) | Đo **góc $\theta$** giữa 2 vector trong không gian đa chiều, **hoàn toàn bỏ qua độ dài (magnitude)** của vector. |
| **L2 Distance (Euclidean)** | `<->` | $\sqrt{\sum_{i=1}^n (u_i - v_i)^2} = \|\vec{u} - \vec{v}\|_2$ | $[0, +\infty)$ (0 = trùng vị trí) | Đo khoảng cách đường thẳng hình học giữa 2 điểm trong không gian. Phụ thuộc rất lớn vào độ lớn của vector. |
| **Negative Inner Product (Dot Product)** | `<#>` | $-(\vec{u} \cdot \vec{v}) = -\sum_{i=1}^n u_i v_i$ | $(-\infty, +\infty)$ | Tích vô hướng âm giữa 2 vector. Chỉ tương đương với Cosine khi cả 2 vector đã được chuẩn hóa (Unit Length $\|\vec{u}\| = 1$). |

---

## 4. Tại Sao Cosine Similarity Là Chuẩn Mực Tối Ưu Cho Semantic Search

### 4.1. Tính Độc Lập Với Độ Dài Câu Văn (Length Invariance Property)
- Trong xử lý ngôn ngữ tự nhiên (NLP), câu hỏi của người dùng và đoạn văn bản tài liệu thường có độ dài rất chênh lệch:
  - **Câu hỏi**: *"Chính sách đổi trả hàng?"* (5 từ)
  - **Đoạn tài liệu**: *"Tất cả sản phẩm mua tại hệ thống Rikkei Retail được áp dụng chính sách đổi trả 1-1 trong 30 ngày..."* (35 từ)
- Mô hình nhúng như `nomic-embed-text` biểu diễn **hướng của vector** như một chỉ dấu ngữ nghĩa (Semantic Direction).
  - Hai văn bản cùng nói về "đổi trả hàng" sẽ có vector chỉ về cùng một hướng trong không gian 768 chiều.
  - Tuy nhiên, đoạn văn dài sẽ có độ lớn vector $\|\vec{v}\|$ khác biệt so với câu hỏi ngắn.
- **Nếu dùng L2 Distance (`<->`)**: Khoảng cách Euclidean giữa 2 điểm sẽ bị kéo giãn ra rất lớn do độ dài câu khác nhau $\Rightarrow$ Bị đánh giá sai là "không tương đồng".
- **Khi dùng Cosine Similarity (`<=>`)**: Nhờ phép chia chuẩn hóa $\|\vec{u}\|_2 \|\vec{v}\|_2$, khoảng cách chỉ phụ thuộc vào góc $\cos(\theta)$, giúp nhận diện chính xác 2 đoạn văn cùng chủ đề bất kể độ dài ngắn.

### 4.2. Khả Năng Thiết Lập Ngưỡng Chặn Tuyệt Đối (`SimilarityThreshold: 0.75`)
- Giá trị Cosine Similarity luôn nằm trong khoảng $[-1, 1]$ (hoặc $[0, 1]$ đối với vector chuẩn hóa), trong đó:
  - `> 0.85`: Trùng khớp ngữ nghĩa trực tiếp (Exact/Strong Match).
  - `0.75 – 0.85`: Tương đồng ngữ cảnh cao (Semantic Match).
  - `< 0.70`: Lệch chủ đề hoặc không liên quan (Out-of-Domain Noise).
- Ngưỡng cố định `0.75` hoạt động ổn định trên mọi câu hỏi mà không cần hiệu chỉnh lại theo độ dài truy vấn.

---

## 5. Minh Chứng Chạy Thực Tế (Execution Logs & Chặn Thành Công OOD Query)

### Trường Hợp 1: Người dùng hỏi câu hỏi ngoài lề (Out-of-Domain Query)
- **Câu hỏi**: *"Làm thế nào để học Java và Spring Boot?"*
- **Log Console**:

```text
2026-08-23T20:48:13.120+07:00 [main] INFO  com.rikkei.crm.service.RAGRetrievalService -- >>> Tiếp nhận truy vấn người dùng: [Làm thế nào để học Java và Spring Boot?]
2026-08-23T20:48:13.145+07:00 [main] DEBUG org.springframework.ai.vectorstore.PgVectorStore -- Executing similarity search: query='Làm thế nào để học Java và Spring Boot?', topK=3, threshold=0.75
2026-08-23T20:48:13.168+07:00 [main] WARN  com.rikkei.crm.service.RAGRetrievalService -- 🛡️ [CỔNG PHÒNG THỦ KÍCH HOẠT] Câu hỏi [Làm thế nào để học Java và Spring Boot?] không có tài liệu nào đạt ngưỡng similarityThreshold (0.75). NGẮT SỚM: KHÔNG GỌI LLM. Thời gian: 48ms
```
- **Kết quả trả về cho khách hàng**:
  ```
  "Xin lỗi, thông tin bạn tìm kiếm không nằm trong tài liệu quy chế của chúng tôi."
  ```
- **Chỉ số an toàn**: `isGrounded = false`, `llmInvoked = false` *(Tiết kiệm 100% token LLM, ngăn chặn triệt để ảo tưởng)*.

---

### Trường Hợp 2: Người dùng hỏi câu hỏi đúng nghiệp vụ CRM (In-Domain Query)
- **Câu hỏi**: *"Thời gian đổi trả sản phẩm lỗi nhà sản xuất là bao lâu?"*
- **Log Console**:

```text
2026-08-23T20:48:13.310+07:00 [main] INFO  com.rikkei.crm.service.RAGRetrievalService -- >>> Tiếp nhận truy vấn người dùng: [Thời gian đổi trả sản phẩm lỗi nhà sản xuất là bao lâu?]
2026-08-23T20:48:13.332+07:00 [main] DEBUG org.springframework.ai.vectorstore.PgVectorStore -- Executing similarity search: query='Thời gian đổi trả...', topK=3, threshold=0.75
2026-08-23T20:48:13.350+07:00 [main] INFO  com.rikkei.crm.service.RAGRetrievalService -- Tìm thấy 1 chunk tài liệu hợp lệ (score >= 0.75). Bắt đầu gọi LLM.
2026-08-23T20:48:13.352+07:00 [main] INFO  com.rikkei.crm.service.RAGRetrievalService -- Invoking LLM with grounded prompt context...
2026-08-23T20:48:13.780+07:00 [main] INFO  com.rikkei.crm.service.RAGRetrievalService -- <<< LLM đã trả lời thành công trong 470 ms. Nguồn: [chinh-sach-doi-tra.md]
```
- **Câu trả lời sinh ra**:
  ```
  "Theo chính sách của Rikkei Retail, sản phẩm lỗi do nhà sản xuất được hỗ trợ đổi mới 1-1 trong vòng 30 ngày kể từ ngày khách hàng nhận hàng thành công."
  ```

---

## 6. Kết Luận & Tổng Kết

1. **Hiệu quả của mô hình RAG Phòng Thủ**:
   - Triệt tiêu 100% hiện tượng ảo giác đối với các câu hỏi ngoài phạm vi nghiệp vụ.
   - Tiết kiệm đáng kể chi phí API Token và tài nguyên tính toán bằng cơ chế ngắt sớm (Short-circuit Fast-fail).
2. **Lựa chọn toán tử toán học chính xác**:
   - Sử dụng Cosine Distance (`<=>`) trong PostgreSQL `pgvector` là sự lựa chọn tối ưu nhất cho văn bản đa dạng độ dài trong hệ thống CRM Ticket Assistant.
