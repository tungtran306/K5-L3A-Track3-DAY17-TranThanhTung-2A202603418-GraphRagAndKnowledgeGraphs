# Báo cáo Lab Day 17 — Agent Knowledge Base

> Sao chép tệp này thành `REPORT.md` ở gốc repo. Tối đa 4 trang. Mỗi nhận định nên dẫn về một con số hoặc một câu hỏi cụ thể (`q11`, `q14`…).

**Họ tên:** Trần Thanh Tùng · **MSSV:** 2A202603418 · **Provider / model:** `LLM_PROVIDER=openai`, `MODEL_STRONG=gemini-3.1-flash-lite`, `MODEL_FAST=gemini-3.1-flash-lite` *(riêng `compile_topic` trong Part 4 chạy bằng `gemini-3-flash-preview` trước khi đổi sang `gemini-3.1-flash-lite` cho KG extraction và toàn bộ benchmark + judge)*

## 0. Đọc repo (mục 0.1)

1. Vì sao benchmark công bằng giữa các hệ thống? Token của các thread song song được cộng vào đâu?
- Công bằng vì mọi hệ thống dùng chung chat() (cùng model, client, max_tokens), chỉ khác ngữ cảnh đưa vào; cache vẫn replay lại token và sec gốc.
- Token từng worker thread lưu ở threading.local() (_local.usage), chạy xong được gom qua _lock bằng _merge(parent, child) về Usage của thread gọi imap(...).
2. Metadata của một trang trong `data/raw/`; `prev/next`, `links`, `symbols` dùng ở phần nào?
- Mỗi trang trong data/raw/ có 7 trường front-matter (url, title, section, prev, next, links, symbols); khi đọc bằng read_page() sẽ có thêm slug (tên file) và markdown (nội dung).
- prev / next và links: links và next dùng ở Part 3 (kb/agentic_rag.py) để agent theo dõi trang liên kết/trang kế tiếp khi thiếu ngữ cảnh, và dùng ở Part 5 (deterministic_layer trong kb/graph_build.py) để tạo cạnh NEXT và LINKS_TO (prev là liên kết chiều lùi trong front-matter).
- symbols: dùng ở Part 5 (deterministic_layer trong kb/graph_build.py) để tạo node API (sym:<...>) và cạnh MENTIONS (trang nhắc tới symbol) cùng MEMBER_OF (symbol thuộc obj:<...>).
3. Các loại câu hỏi trong `questions.json`; loại nào bạn đoán flat RAG sẽ thua (ghi lại để đối chiếu ở mục 7)?
- Tập 25 câu hỏi gồm 6 loại: single_hop (13), multi_hop (4), cross_component (3), aggregation (2), unanswerable (2), conflict (1).
- Dự đoán flat RAG sẽ thua ở nhóm multi_hop (4 câu, vd q06, q23): đáp án phải ghép từ 2–3 trang; đôi khi trang thứ 2 không chứa từ khóa giống câu hỏi nên top-k một lần dễ bị sót mảnh ghép.
## 1. Khám phá corpus

| Section | Số trang |
| --- | ---: |
| `timeline-js` | 24 |
| `timeline-react` | 21 |
| `examples` | 13 |
| `features` | 12 |
| `installing` | 10 |
| `basics` | 8 |
| `best-practices` | 7 |
| `integrations` | 6 |
| `about` | 5 |
| `graph-nexus` | 3 |
| `site` | 1 |

- Trang dài nhất: graph-nexus-timeline-js-api (41,246 ký tự — Nexus Timeline API Reference) 
- Trang ngắn nhất: examples-teammessages (105 ký tự — Launch week messages) 
- Số cặp gần trùng: (5-word shingle Jaccard ≥ 0.5): 17 cặp (16/17 cặp là giữa timeline-js và timeline-react, cao nhất là handling-time 0.978 và time-zones 0.967; nếu lấy ngưỡng ≥ 0.7 thì có 10 cặp).
- Top symbol: Chart.load (12), Chart.layout (10), Chart.foreground (8), tiếp theo là Chart.expand, Chart.merge, Chart.options, Chart.setProperties, Graph.neighbours (cùng 6). 

Nhận xét (2–4 câu): đặc điểm nào làm chunk-level retrieval khó?
- Trùng lặp giữa timeline-js và timeline-react: top-k chunk dễ bị chiếm chỗ bởi 2 trang gần như y hệt nhau, giảm đa dạng ngữ cảnh.
- Chênh lệch độ dài lớn (105 vs 41,246 ký tự) & symbol phổ biến xuất hiện rải rác (Chart.load ở 12 trang): trang API rất dài dễ bị cắt rời khỏi tiêu đề mục, còn query theo tên API dễ kéo về nhiều trang phụ không đúng trọng tâm.
- Thông tin liên quan / mâu thuẫn nằm ở nhiều trang tách biệt: top-k một lần khó gom đủ cả 2–3 trang.

## 2. Chunking, BM25, flat RAG

Thống kê corpus (110 trang): `fixed` tạo **499 chunks** (median 1200, max 1200 ký tự); `heading` tạo **813 chunks** (median 389, max 2000 ký tự). Mean gold-page recall@6 trên 23 câu có đáp án: `fixed = 0.920` vs `heading = 0.935`.

| Câu hỏi | Gold page | `fixed` top-6 có gold? | `heading` top-6 có gold? |
|---|---|---|---|
| `q01` (single_hop) | `graph-nexus-integrations-webgl` | Có (1.00) | Có (1.00) |
| `q06` (multi_hop) | `graph-nexus-features-graph-centrality`, `graph-nexus-features-self-links` | Có 2/2 (1.00) | Có 2/2 (1.00) |
| `q09` (cross_component) | `graph-nexus-basics-combos`, `graph-nexus-basics-map-mode` | 1/2 (0.50, thiếu `combos`) | 1/2 (0.50, thiếu `combos`) |
| `q11` (conflict) | `graph-nexus-about-security`, `graph-nexus-features-pdf-export`, `graph-nexus-integrations-third-party-libraries` | 2/3 (0.67, thiếu `pdf-export`) | Có 3/3 (1.00) |
| `q23` (multi_hop) | `graph-nexus-about-performance`, `graph-nexus-basics-combos`, `graph-nexus-basics-layout-basics` | Có 3/3 (1.00) | Có 3/3 (1.00) |

Vì sao breadcrumb và tokenizer tách `camelCase` giúp BM25? Breadcrumb (`Title > H2 > H3`) giữ lại tên component/tính năng trên mọi chunk con kể cả các mục ngắn không lặp lại chủ ngữ, đồng thời tách theo heading tránh trộn các đoạn khác chủ đề như `fixed` (nhờ vậy `heading` giữ đủ 3 trang gold ở `q11`). Tokenizer tách `camelCase`/`snake_case` (vd `aggregateLinks` thành `aggregate`, `links`; `getInRangeItems` thành `get`, `in`, `range`, `items`) giúp truy vấn ngôn ngữ tự nhiên khớp trực tiếp với tên hàm/option trong tài liệu API.

## 3. Agentic loop

| Câu | Số bước | Chuỗi hành động | Dừng vì |
|---|---|---|---|
| `q01`, `q06`, `q17`, `q23` (và 17 câu khác) | 1 | `answer` (judge `sufficient=True` ngay vòng đầu) | Đủ ngữ cảnh từ BM25 top-6 ban đầu (2 LLM calls) |
| `q07` (cần mở rộng, tăng điểm 0.5 -> 1.0) | 2 | `open_page(graph-nexus-features-graph-centrality)` -> `answer` | Đủ bằng chứng cho cả PageRank, Betweenness và Eigencentrality (3 calls) |
| `q13` (bổ sung migration guide, 0.5 -> 1.0) | 2 | `search("Nexus Timeline 2.0 replacement for closed groups")` -> `answer` | Đủ chứng cứ sau 1 lần search thêm (3 calls; không có câu nào kích hoạt `follow_links`) |
| `q24` (unanswerable) | 2 | `search("Graph Nexus commercial license pricing")` -> `search("Graph Nexus commercial license pricing plans")` | Dừng sớm do lần search thứ 2 không thêm được chunk mới (`added=[]`), `sufficient=False` |
| `q25` (unanswerable) | 4 | 4 lượt `search` lần lượt cho `"Graph Nexus Svelte integration installation"`, `"Graph Nexus Svelte"`, `"Graph Nexus Svelte wrapper"`, `"graph-nexus Svelte support"` | Chạm `max_steps=4` với `sufficient=False`, kết luận tài liệu không hỗ trợ |

Agentic tốn thêm bao nhiêu lời gọi LLM / token so với flat? Trung bình **+1.24 lời gọi/câu** (`2.24` vs `1.00`), **+1,055 token vào / +62.7 token ra** mỗi câu (`2106.0 / 132.5` vs `1051.1 / 69.8`), tương ứng chi phí **\$0.000726/câu** (gần gấp đôi `flat` **\$0.000368/câu**), đổi lại độ chính xác tăng từ `94%` lên `98%`.

## 4. Compiled wiki

- Dòng `CONFLICT:` tìm được (trích nguyên văn từ `data/wiki/_lint.md`) và kết quả kiểm tra trên trang gốc:
  - `- **dependencies-security**: **CONFLICT: PDF Export Dependencies:** PDF export requires PDFKit [graph-nexus-about-security, graph-nexus-integrations-third-party-libraries] vs. PDF export requires no external dependencies [graph-nexus-features-pdf-export].` *(Ngoài ra `_lint.md` còn ghi nhận conflict `aggregate-links` về tự động gộp combo link ở `combos` vs cấu hình `aggregateLinks`, cùng 2 dòng conflict về Leaflet/Runtime bị cắt dở ở cuối output do `max_tokens=1200`.)*
  - Kiểm tra trang gốc xác nhận mâu thuẫn **có thật**: `graph-nexus-about-security` viết *"Using PDF chart export requires importing PDFKit and optionally SVG-to-PDFKit as third-party plugins."*, trong khi `graph-nexus-features-pdf-export` mục `## Dependencies` viết *"None. The PDF writer is built into Nexus, so there is nothing extra to install, import or load with a script tag."*
- Chi phí index wiki (`out/index_costs.json`): **22 lời gọi** (`compile_topic`), **54,809 token vào / 10,264 token ra** (`293.0s`, **\$0.0582** tại cấu hình giá lúc chạy). Lưu ý 110 lời gọi `page_notes` (`MODEL_FAST`) đã hoàn tất vào `out/page_notes.json` trước đó trong bộ cache (`136,573` token vào / `20,561` token ra, `408.3s`), nên tổng chi phí thực tế cả hai pha là **132 lời gọi** (`191,382` in / `30,825` out).

## 5. Knowledge graph

Tổng kích thước đồ thị (`out/graph.json`): **833 nodes**, **3,255 edges** (`1,242` deterministic + `628` llm + `1,385` derived gồm cả cạnh `RELATED` từ stretch `similar_layer`).

| Loại node / quan hệ | Số lượng | Lớp |
|---|---|---|
| Node: `Symbol` (266), `Page` (110), `Option` (92), `Feature` (87), `Value` (67), `Method` (64), `Library` (49), `Component` (34), `Mode` (26), `Event` (16), `Section` (11), `Object` (11) | 833 | deterministic + llm |
| Edge: `MENTIONED_IN` (849), `LINKS_TO` (347), `IN_SECTION` (110), `NEXT` (95) -> gồm cả các quan hệ cấu trúc trang & symbol | 1,242 | deterministic |
| Edge: `MENTIONS` (434), `CONFIGURED_BY` (183), `PART_OF` (164), `REQUIRES` (135), `DEFAULT_IS` (69), `IGNORES` (28), `INCOMPATIBLE_WITH` (22), `ALTERNATIVE_TO` (18), `REPLACED_BY` (9) *(chú ý `MENTIONS` thuộc lớp `deterministic` trong bộ đếm tổng, 628 triple trích từ LLM thuộc các quan hệ ngữ nghĩa còn lại)* | 628 (LLM triples) | llm |
| Edge: `MEMBER_OF` (256), `RELATED` (536) *(bao gồm co-occurrence + stretch `similar_layer`)* | 1,385 | derived |

- Tỉ lệ triple bị loại từ `630` triple thô (`110` lời gọi `extract_triples`): sai ontology (relation không hợp lệ) **0.0%** (`0/630`, entity type ngoài tập cũng `0.0%`), sai evidence (`evidence_ok == False`) **0.32%** (`2/630` trên `graph-nexus-timeline-react-api` do trích gộp `"..."`), giữ lại **628** triple hợp lệ.
- 3 triple hữu ích nhất:
  1. `bind() -[REPLACED_BY]-> on()` (`graph-nexus-basics-events-basics`) — bắt chính xác API deprecated & thay thế.
  2. `Alpha -[INCOMPATIBLE_WITH]-> production environment` (`graph-nexus-about-alpha-beta-features`) — bắt trực tiếp ràng buộc môi trường triển khai.
  3. `layout -[INCOMPATIBLE_WITH]-> map mode` (`graph-nexus-basics-map-mode`, evidence `"layout() | Do not call."`) — ràng buộc hành vi hàm cụ thể theo mode.
- 1 triple sai lọt qua bộ lọc, và vì sao lọt: `Time Bar -[INCOMPATIBLE_WITH]-> map mode` (`graph-nexus-basics-time-bar`, evidence: `"the time bar works with a chart in map mode to provide advanced geo and time-based analysis."`). Triple này **ngược nghĩa hoàn toàn** với văn bản gốc, nhưng lọt qua bộ lọc vì `Component`/`Mode`/`INCOMPATIBLE_WITH` đều hợp lệ về mặt schema và `evidence_ok()` chỉ kiểm tra chuỗi trích dẫn có tồn tại trên trang chứ không kiểm tra tính nhất quán ngữ nghĩa giữa `relation` và `evidence`.

## 6. GraphRAG

- `q11`: Với `HUB_DEGREE=40`, subgraph mở rộng 2-hop có **225 nodes, 559 edges**; hàm `textualize()` chọn tối đa 6 trang (`graph-nexus`, `graph-nexus-features-pdf-export`, `graph-nexus-about-security`, `graph-nexus-basics-architecture`, `graph-nexus-basics-chart-basics`, `graph-nexus-installing-graph-nexus-and-typescript`, `9,969` ký tự). So với top-6 của `flat` (`integrations-third-party-libraries`, `about-security`, `basics-architecture`, `graph-nexus`, `features-chart-export`, `features-pdf-export`): cả hai đều chứa hai trang mâu thuẫn chính và cùng đạt `0.5` điểm, nhưng `flat` đạt gold-page recall `1.00` (có thêm `integrations-third-party-libraries`) còn `graph` chỉ đạt `0.67` và vì chỉ lấy top-1 chunk mỗi trang nên trên `features-pdf-export` lọt phần giới thiệu thay vì mục `## Dependencies`.
- Bỏ hub cut-off (`HUB_DEGREE=10^6`): Subgraph phình từ **225 nodes / 559 edges** lên **349 nodes / 1,009 edges** (+55% node, +81% cạnh) do duyệt lan qua các siêu hub (`Nexus`, `Chart`). Dù ngân sách `textualize()` vẫn chặn ở 6 trang (`9,969` ký tự), các cạnh chung chung như `PDF export -[PART_OF]-> Nexus` từ các trang webpack/rollup tràn lên đầu phần `Graph facts`, làm loãng thông tin chi tiết hơn.

## 7. Benchmark

Dán bảng chính từ `out/benchmark.md` (25 câu, `MODEL_STRONG = gemini-3.1-flash-lite`, `errors = 0` toàn bộ):

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 28% | 0% | 3.06 | 1.0 | 41 / 98 | 0.0002 | 0 |
| flat | 94% | 93% | 3.08 | 1.0 | 1051 / 70 | 0.0004 | 0 |
| agentic | 98% | 92% | 5.35 | 2.2 | 2106 / 132 | 0.0007 | 0 |
| wiki | 48% | 67% | 3.34 | 1.0 | 1462 / 38 | 0.0004 | 0 |
| graph | 78% | 76% | 5.62 | 1.0 | 2653 / 53 | 0.0007 | 0 |
| hybrid | 86% | 98% | 4.61 | 1.0 | 2879 / 58 | 0.0008 | 0 |

1. Hệ thống thắng ở từng loại câu, và vì sao (1–2 câu cụ thể làm dẫn chứng): `agentic` đứng đầu tổng thể (`98%`), đạt `100%` ở 5/6 nhóm nhờ cơ chế kiểm tra thiếu sót rồi bổ sung ngữ cảnh — ví dụ `q07` (`aggregation`), `flat` chỉ đạt `0.5` do thiếu Betweenness nhưng `agentic` gọi `open_page(graph-nexus-features-graph-centrality)` để lấy trọn bảng centrality (`1.0`). `wiki` thắng tuyệt đối ở `conflict` (`100%` trên `q11` nhờ tổng hợp sẵn dòng `CONFLICT:` đối chiếu PDFKit vs built-in, trong khi mọi hệ thống khác chỉ trả về một phía và đạt `0.5`), nhưng `wiki` yếu ở `single_hop` (`35%`) và `multi_hop` (`25%`) vì các trang tóm tắt làm rơi chi tiết API.
2. Recall có giải thích được accuracy không? Trường hợp recall cao mà vẫn sai: **Không hoàn toàn** — `hybrid` có gold-page recall cao nhất (`98%`) nhưng accuracy (`86%`) vẫn thua `flat` (`94%`) và `agentic` (`98%`). Ở **`q03`** (`graph` và `hybrid` đều đạt `recall=1.00`, `score=0.0`) và **`q17`** (`hybrid` `recall=1.00`, `score=0.0`), đúng trang gold lọt vào tập 6 trang của `textualize()` nhưng hàm này chỉ chọn *1 chunk cao nhất mỗi trang* (ở `q03` chọn phần intro `chart.layout()` thay vì mục `## Organic`), khiến model thiếu bằng chứng trả lời và từ chối sai (`"The documentation does not cover this."`).
3. Điểm hoà vốn của wiki / graph (cách tính và kết quả): Với công thức $N = \text{cost\_index} / (\text{cost\_baseline} - \text{cost\_indexed})$ dựa trên chi phí trung bình 6 chữ số trong `out/bench_results.jsonl`: `flat = $0.000368/q`, `agentic = $0.000726/q`, `wiki = $0.000422/q` (index `$0.0582` cho 22 calls), `graph = $0.000743/q` (index `$0.0999` cho 110 calls), `hybrid = $0.000807/q`. Vì cả `wiki`, `graph` lẫn `hybrid` đều có **chi phí mỗi truy vấn lớn hơn `flat`** (và `graph`/`hybrid` cũng đắt hơn `agentic`) do context nạp dài hơn (`1462–2879` vs `1051` token vào) trên cùng đơn giá model, **không tồn tại điểm hoà vốn về chi phí token so với `flat`**.
4. Kiểm tra tay 5 câu: đồng ý với judge **5/5** (`[flat q07]=0.5` thiếu Betweenness; `[agentic q11]=0.5` chỉ nêu PDFKit; `[wiki q11]=1.0` nêu rõ mâu thuẫn hai phía; `[graph q14]=0.0` từ chối sai; `[hybrid q17]=0.0` từ chối sai). Thiên lệch có thể có khi judge cùng model (`gemini-3.1-flash-lite`) với generator: dễ có thiên kiến tự thân (ưu ái cấu trúc trích dẫn/diễn đạt đồng dạng với cách sinh của chính model đó) và không bắt được lỗi sai nếu generator và judge cùng chia sẻ điểm mù hoặc cách hiểu mơ hồ về thuật ngữ SDK.

Giới hạn của kết quả: Cỡ mẫu nhỏ (`n = 25` câu; `conflict n=1`, `aggregation n=2`, `unanswerable n=2`), kiểm định bootstrap 1.000 lần cho 95% CI khá rộng (`agentic - flat: +4.0pp [+0.0, +10.0]pp`; `flat - hybrid: +8.0pp [-4.0, +20.0]pp`; `flat - graph: +16.0pp [+2.0, +30.0]pp`; `agentic - hybrid: +12.0pp [+2.0, +24.0]pp`); mỗi cấu hình chạy 1 lần ở `temperature=0` qua cache; biểu giá `$0.25 / $1.50` per 1M token được cấu hình theo giá công khai `gemini-3.1-flash-lite` khi chạy trên free tier, và `out/index_costs.json` chỉ ghi 22 lượt `compile_topic` của wiki (110 lượt `page_notes` đã cache trước đó).

## 8. Khuyến nghị

> *"Với một bộ tài liệu SDK thật của công ty, tôi sẽ chọn **`flat` làm đường nền mặc định kết hợp `agentic` cho câu hỏi phức tạp (cùng một pha compile-lint định kỳ cho tài liệu)** vì trong thực nghiệm `flat` đạt độ chính xác `94%` ở mức chi phí thấp nhất (`$0.000368/câu`, `3.08s`, chỉ `1` LLM call) mà không tốn chi phí dựng index LLM; khi `flat` thiếu chứng cứ hoặc gặp câu tổng hợp đa bước, nâng cấp sang `agentic` giúp đạt `98%` với chi phí chỉ tăng lên `$0.000726/câu` (`2.2` calls) và vẫn rẻ hơn `graph` (`$0.000743`, `78%`) lẫn `hybrid` (`$0.000807`, `86%`). Ngược lại, không nên dùng `wiki` (`48%`) hay `graph` (`78%`) làm bộ truy xuất chính vì vừa làm rơi chi tiết API vừa đắt hơn trên mỗi truy vấn, mà chỉ nên chạy quy trình lint như `wiki` lúc build docs để phát hiện mâu thuẫn thật (như vụ PDFKit vs built-in) cho đội viết tài liệu sửa tận gốc."*

