"use client";

import React, { useMemo, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Bot,
  Boxes,
  CheckCircle2,
  Compass,
  Download,
  FileSpreadsheet,
  FileText,
  FolderArchive,
  GitBranch,
  BookOpenCheck,
  Code2,
  GitCompareArrows,
  Globe,
  HelpCircle,
  Ruler,
  Scale,
  ScanSearch,
  Send,
  Mic,
  ShieldCheck,
  Sparkles,
  TrendingUp,
  Video,
} from "lucide-react";
import { AdvisorChatTurn, sendAdvisorChat } from "@/lib/api";

type CategoryFilter =
  | "ALL"
  | "SALES_RISK"
  | "FORECASTING"
  | "DOCUMENTS"
  | "PHOTOS_QUALITY"
  | "OPERATIONS_LAND";

interface CapabilityCardSpec {
  id: string;
  category: CategoryFilter;
  badge: string;
  title: string;
  subtitle: string;
  icon: React.ComponentType<{ className?: string }>;
  accentClass: string;
  useCases: string[];
  acceptedFiles: string;
  formatChecklist: string[];
  starterPrompt: string;
  templateFilename?: string;
  templateCsvContent?: string;
  itSpec: string;
}

const CAPABILITIES: CapabilityCardSpec[] = [
  {
    id: "causal-promo-discount-uplift",
    category: "SALES_RISK",
    badge: "Promo & Retention ROI",
    title: "Find Which Customers Actually Respond to Discounts & Outreach (Stop Paying 'Sure Things')",
    subtitle:
      "Standard predictions tell you who might cancel—this tells you who will stay BECAUSE you send an offer, separating true 'Persuadables' from 'Sure Things' (who renew anyway at full price) and 'Do-Not-Disturb' accounts.",
    icon: GitCompareArrows,
    accentClass: "text-fuchsia-400 bg-fuchsia-500/15 ring-fuchsia-500/40",
    useCases: [
      "Discount & Coupon Protection: Stop giving 15%–20% discounts to loyal 'Sure Thing' buyers who would have purchased at full margin anyway",
      "Retention & Sales Outreach: Focus account managers only on 'Persuadable' clients where a call or offer genuinely flips the outcome",
      "De-Confounded Promo Audits: Measure whether a past campaign truly worked even when sales reps only sent offers to struggling accounts",
    ],
    acceptedFiles: "Excel exported as .csv (or .parquet)",
    formatChecklist: [
      "One row per customer, lead, subscriber, or store.",
      "Include normal pre-offer customer traits (plan, spend, tenure, engagement, support calls), a Yes/No or 1/0 column showing who received the offer/action (e.g., Promo_Discount_Sent), and the outcome column (e.g., Renewed = 1/0 or Spend_USD).",
      "Optional: Add new undecided customers at the bottom with Promo_Discount_Sent and Renewed left blank to get an instant Target / Hold Offer list.",
    ],
    starterPrompt:
      "Measure the true causal lift of our promotion after removing historical targeting bias, split customers into Persuadables vs. Sure Things and Do-Not-Disturb, and calculate how much promo budget we save.",
    templateFilename: "template_promo_discount_uplift.csv",
    templateCsvContent:
      "Customer_ID,Plan_Tier,Tenure_Months,Monthly_Spend_USD,Engagement_Index,Price_Sensitivity_Index,Support_Calls_90d,Promo_Discount_Sent,Renewed\n" +
      "CUST_01,Enterprise,32,480,1.4,-0.8,0,0,1\n" +
      "CUST_02,Growth,11,230,0.1,1.2,2,1,1\n" +
      "CUST_03,Growth,10,225,0.0,1.1,2,0,0\n" +
      "CUST_04,Starter,5,110,-1.1,-0.9,7,1,0\n",
    itSpec: "Engine: CausalPFN Amortized In-Context Causal Transformer (:3013, Apache-2.0) · Cross-fitted CATE + Qini Policy Curve",
  },
  {
    id: "spreadsheet-prediction",
    category: "SALES_RISK",
    badge: "Sales, Finance & Risk",
    title: "Predict Customer Risk, Sales Outcomes & Fair Prices",
    subtitle:
      "Turn any historical spreadsheet into instant predictions for new customers, loans, invoices, deals, or prices—without building formulas or training models.",
    icon: FileSpreadsheet,
    accentClass: "text-emerald-400 bg-emerald-500/15 ring-emerald-500/40",
    useCases: [
      "Flag which customers are likely to cancel a subscription or stop ordering",
      "Score which B2B invoices, tenants, or borrowers carry high late-payment or default risk",
      "Rank which incoming sales leads are most likely to close this quarter",
      "Estimate fair market price, shipping cost, or expected insurance claim payout",
    ],
    acceptedFiles: "Excel exported as .csv (or .parquet)",
    formatChecklist: [
      "One row per customer, deal, invoice, or item—with normal descriptive columns (industry, plan, tenure, region, balance, etc.).",
      "Include one column with the known past outcome (for example: Cancelled = Yes/No, Defaulted = 1/0, or Final_Price = dollar amount).",
      "Paste the new rows you want predicted at the bottom of the sheet and leave their outcome cell blank—or save the sheet once in Saved Predictors to score future files that don't have the outcome column at all.",
    ],
    starterPrompt:
      "Score the blank rows at the bottom of this spreadsheet, rank the highest-risk or highest-value records, and explain the top 3 factors driving the predictions.",
    templateFilename: "template_predict_customer_outcomes.csv",
    templateCsvContent:
      "Customer_ID,Industry,Plan_Tier,Monthly_Spend_USD,Support_Calls_90d,Late_Invoices_Count,Will_Cancel\n" +
      "CUST_101,Retail,Growth,1450,1,0,No\n" +
      "CUST_102,Logistics,Enterprise,4200,7,3,Yes\n" +
      "CUST_103,Healthcare,Starter,390,0,0,No\n" +
      "CUST_104,Retail,Growth,1180,6,2,Yes\n" +
      "CUST_105,Manufacturing,Enterprise,5100,1,0,No\n" +
      "CUST_201_NEW,Logistics,Enterprise,3950,6,2,\n" +
      "CUST_202_NEW,Healthcare,Growth,1600,0,0,\n",
    itSpec: "Engine: TabICLv2 (:3002, Apache-2.0/MIT) · Automatic leakage blocker · Local private inference",
  },
  {
    id: "multi-file-company-data",
    category: "SALES_RISK",
    badge: "Multi-File Company Data",
    title: "Predict Across Multiple Linked Spreadsheets (No Merging Needed)",
    subtitle:
      "When your records live across separate exports—like Customers, Orders, Payment Disputes, and Support Tickets—upload them together in one .zip folder without asking IT to join them.",
    icon: Boxes,
    accentClass: "text-pink-400 bg-pink-500/15 ring-pink-500/40",
    useCases: [
      "Score merchant or account credit risk using raw exports from your CRM, billing system, and helpdesk simultaneously",
      "Catch subtle risk patterns across linked activity (for example: an international order with multiple retries AND a rejected dispute on that same order)",
      "Discover which secondary activity table actually drives customer retention or default",
    ],
    acceptedFiles: ".zip folder containing 2+ .csv spreadsheets (or a .sqlite / .db file)",
    formatChecklist: [
      "Place 2 or more .csv spreadsheets inside one .zip folder (e.g., accounts.csv, orders.csv, support_tickets.csv).",
      "Keep matching ID column names where files connect (for example, Account_ID appears in both accounts.csv and orders.csv).",
      "In your main table (e.g., accounts.csv), leave the outcome column blank for the active accounts you want scored.",
    ],
    starterPrompt:
      "Connect all spreadsheets in this ZIP folder automatically, score the blank accounts for risk, tell me which activity files carry the strongest warning signals, and list the top 5 highest-risk accounts.",
    templateFilename: "template_main_accounts_table.csv",
    templateCsvContent:
      "Account_ID,Company_Size,Industry,Tenure_Months,Account_Default\n" +
      "ACC_01,Enterprise,Retail,24,0\n" +
      "ACC_02,Growth,Logistics,8,1\n" +
      "ACC_03_TO_SCORE,Enterprise,Logistics,11,\n",
    itSpec: "Engine: RelICL Multi-Hop Graph + TabICLv2 (:3008, Apache-2.0) · Zero-fanout entity holdout validation",
  },
  {
    id: "sales-demand-forecasting",
    category: "FORECASTING",
    badge: "Planning & Inventory",
    title: "Forecast Future Sales, Demand, Cash Flow & Staffing",
    subtitle:
      "Project daily, weekly, or monthly numbers forward—complete with expected, upside, and downside safety bands across one or hundreds of products/locations.",
    icon: TrendingUp,
    accentClass: "text-cyan-400 bg-cyan-500/15 ring-cyan-500/40",
    useCases: [
      "Forecast next 30–90 days of unit demand per SKU or warehouse to prevent stockouts and over-ordering",
      "Project weekly revenue, cash collections, or store foot traffic across branches",
      "Plan call-center, clinic, or shift staffing based on historical hourly/daily volume",
    ],
    acceptedFiles: "Excel exported as .csv (or .parquet)",
    formatChecklist: [
      "Include a Date or Timestamp column sorted chronologically (e.g., 2026-01-01, 2026-01-02...) at regular intervals.",
      "Include the numeric column you want projected (e.g., Units_Sold, Revenue_USD, Visits).",
      "Optional: Include an Item_ID or Store_ID column if your sheet stacks history for multiple products or branches.",
    ],
    starterPrompt:
      "Forecast the next 14 periods from this historical sheet, show the expected projection along with high/low safety ranges, and highlight any items trending sharply up or down.",
    templateFilename: "template_demand_forecast.csv",
    templateCsvContent:
      "Date,Product_ID,Units_Sold\n" +
      "2026-11-01,SKU_COFFEE_1KG,120\n" +
      "2026-11-02,SKU_COFFEE_1KG,134\n" +
      "2026-11-03,SKU_COFFEE_1KG,128\n" +
      "2026-11-04,SKU_COFFEE_1KG,142\n" +
      "2026-11-05,SKU_COFFEE_1KG,155\n" +
      "2026-11-06,SKU_COFFEE_1KG,149\n",
    itSpec: "Engine: Amazon Chronos-3 (:3001, Apache-2.0) · Probabilistic P10/P50/P90 quantiles + rolling backtest",
  },
  {
    id: "prescriptive-budget-inventory-optimizer",
    category: "FORECASTING",
    badge: "Optimal Budgets & Ordering",
    title: "Compute Exact Optimal Order Quantities & Budget Allocations",
    subtitle:
      "Go from predictions to exact action: find the mathematically best quantities to buy, fund, or staff so you maximize profit without exceeding your dollar budget, storage space, or safety-stock rules.",
    icon: Scale,
    accentClass: "text-emerald-400 bg-emerald-500/15 ring-emerald-500/40",
    useCases: [
      "Inventory & Purchasing: Decide exact whole-unit order quantities across 20 to 5,000 SKUs under a fixed purchasing budget and warehouse cubic-meter limit",
      "Capital & Marketing Allocation: Select which projects, stores, or campaigns to fund when total requests exceed available budget",
      "What-If Executive Planning: See automatically how much extra profit a 10% or 20% larger budget would unlock—and which bottleneck binds first",
    ],
    acceptedFiles: "Excel exported as .csv (or chained directly after a Demand Forecast)",
    formatChecklist: [
      "One row per product, project, branch, or shift.",
      "Include Unit_Cost (dollars per unit), Unit_Profit (or expected net return per unit), Min_Safety_Units (mandatory floor, can be 0), and Max_Demand_Units (maximum useful units).",
      "Optional: Add a secondary resource column like Volume_m3 or Labor_Hours and a Category column for diversification caps.",
    ],
    starterPrompt:
      "Find the exact whole-unit quantities that maximize total profit within my budget and space limits, show how much extra profit this unlocks versus a standard rule-of-thumb, and break down spend by category.",
    templateFilename: "template_optimal_budget_and_inventory.csv",
    templateCsvContent:
      "SKU_ID,Product_Name,Category,Unit_Cost_USD,Unit_Profit_USD,Min_Safety_Units,Max_Forecast_Demand,Pallet_m3_Per_Unit\n" +
      "SKU_01,Espresso Machine Pro,Appliances,420,175,4,28,0.85\n" +
      "SKU_02,Arabica Beans 1kg,Consumables,14,13.5,40,260,0.015\n" +
      "SKU_03,Digital Barista Scale,Accessories,45,38,10,95,0.018\n" +
      "SKU_04,Patio Heater Tower,Seasonal,310,92,0,30,1.15\n",
    itSpec: "Engine: HiGHS Branch-and-Cut MILP & Dual Simplex Solver (:3012, MIT) · Provable global optimum + shadow prices",
  },
  {
    id: "private-company-knowledge-citation-rag",
    category: "DOCUMENTS",
    badge: "Private Company Knowledge Q&A",
    title: "Ask Questions Across Confidential Contracts, Manuals & Call Logs with Exact Quotes",
    subtitle:
      "Search across company contracts, SOP manuals, extracted PDF tables, and recorded call transcripts 100% inside your private network—with clickable verbatim quote highlights and zero cloud leakage.",
    icon: BookOpenCheck,
    accentClass: "text-emerald-400 bg-emerald-500/15 ring-emerald-500/40",
    useCases: [
      "Legal, Procurement & Compliance: Pinpoint exact SLA penalties, breach notification deadlines, and arbitration clauses across master agreements",
      "Operations & Quality Audits: Cross-check what technicians said on an incident call transcript against your official SOP quarantine rules in one question",
      "Air-Gapped Department Brain: Save company policies in My Data (@slug) and ask questions anytime with guaranteed character-exact source quotes",
    ],
    acceptedFiles: "Documents (.md, .txt, .pdf), .zip folders of manuals/policies, OR saved @MyData files & call transcripts",
    formatChecklist: [
      "Upload a .md, .txt, or .pdf policy/contract—or zip an entire folder of company manuals and call transcripts into one .zip pack.",
      "You can also reference any saved files in My Data by typing @filename in your question.",
      "Every answer highlights the exact verbatim sentence inside the source document and refuses to guess if the fact is not in your files.",
    ],
    starterPrompt:
      "Search across these company documents to answer my question with inline citations, verify exact verbatim quotes and thresholds, and flag any compliance risks.",
    itSpec: "Engine: Hybrid Okapi BM25 + Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B (:3014, Apache-2.0) · S3 vector cache + Claim Faithfulness Guard",
  },
  {
    id: "pdf-invoices-to-spreadsheets",
    category: "DOCUMENTS",
    badge: "Paperwork Automation",
    title: "Turn PDFs, Invoices, Statements & Contracts into Clean Spreadsheets",
    subtitle:
      "Pull structured line-item tables, prices, dates, and fee schedules out of messy PDFs or photographed documents so you can total, audit, or export them to Excel immediately.",
    icon: FileText,
    accentClass: "text-amber-400 bg-amber-500/15 ring-amber-500/40",
    useCases: [
      "Extract every line item, quantity, unit cost, and total from supplier invoices or purchase orders",
      "Convert multi-page bank statements, freight manifests, or rate cards into filterable tables",
      "Audit photographed receipts or signed delivery forms and sum charges by category",
    ],
    acceptedFiles: ".pdf, Word (.docx), PowerPoint (.pptx), document photos (.png, .jpg), or a .zip of many PDFs",
    formatChecklist: [
      "Upload the original digital PDF/Word file or a clear, readable photo/scan of the printed page.",
      "No pre-setup or template mapping required—tables on the page are detected and converted into rows and columns automatically.",
      "Have hundreds of invoices? Compress them into a .zip folder and run them together in Bulk Processing.",
    ],
    starterPrompt:
      "Extract all tables and line items from this document into a clean spreadsheet, verify the totals, and summarize the largest charges.",
    itSpec: "Engine: IBM Docling (:3003, MIT) + Built-in SQL table querying & 1-click CSV/Excel download",
  },
  {
    id: "video-throughput-wait-times",
    category: "PHOTOS_QUALITY",
    badge: "Video Throughput & Wait Times",
    title: "Track Moving Items, Traffic & Queue Wait Times in Video",
    subtitle:
      "Count unique items, vehicles, pallets, or shoppers moving across a camera clip without double-counting—while measuring exact wait times and flagging jammed or stalled bottlenecks.",
    icon: Video,
    accentClass: "text-amber-400 bg-amber-500/15 ring-amber-500/40",
    useCases: [
      "Production & Packaging Lines: Count exact units passing a conveyor line per minute and flag jammed or stalled items immediately",
      "Retail, Branches & Venues: Count doorway foot traffic (entering vs. exiting) and measure customer queue wait times in seconds",
      "Warehouses, Ports & Parking: Track forklifts, trucks, containers, or livestock moving through gates across one clip or a .zip folder of camera clips",
    ],
    acceptedFiles: "Video clips (.mp4, .mov, .webm, .avi) OR a .zip folder of multiple clips",
    formatChecklist: [
      "Upload a fixed-camera .mp4, .mov, or .webm clip (standard phone, CCTV, or overhead line camera).",
      "Name the moving objects you want tracked in plain words (e.g., 'cardboard box', 'person', 'car, truck', 'bottle').",
      "You get back a playable annotated video with ID tags + an Excel-ready spreadsheet with one row per unique tracked object.",
    ],
    starterPrompt:
      "Track every [type the moving object name] across this video without double-counting, count how many cross the center line, and flag any items that stall or wait longer than 2 seconds.",
    itSpec: "Engine: Grounding DINO + Meta SAM 2.1 + Kalman ByteTrack (:3011, Apache-2.0) · H.264 annotated MP4 + SQL track ledger",
  },
  {
    id: "general-object-counting-measurement",
    category: "PHOTOS_QUALITY",
    badge: "Visual Counting & Measurement",
    title: "Find, Count & Measure Any Object in Photos",
    subtitle:
      "Not limited to pre-programmed items: describe ANY object in plain words and the system outlines every match, counts totals by type, and measures exact surface coverage.",
    icon: ScanSearch,
    accentClass: "text-violet-400 bg-violet-500/15 ring-violet-500/40",
    useCases: [
      "Warehouse & Logistics: Count boxes on pallets, drums, bags, pipes, lumber, or loading-bay trucks",
      "Retail & Consumer Goods: Count bottles, cans, facings, or empty out-of-stock gaps on store shelves",
      "Agriculture, Drone & Property: Count trees, fruit, livestock, solar panels, vehicles, or roofing tiles",
      "Materials & Lab: Measure what % of a surface is covered by aggregate, rust, vegetation, or coating",
    ],
    acceptedFiles: "Single photo (.jpg, .png, .webp) OR a .zip folder of hundreds of photos",
    formatChecklist: [
      "Standard phone, security camera, or drone photos work out of the box—no special markers needed.",
      "In your request, simply name the objects you want counted in everyday English (e.g., 'cardboard box, wooden pallet' or 'car, delivery van').",
      "To audit 50 to 5,000+ photos at once, zip the folder and run it in Bulk Processing or attach the .zip in Workbench.",
    ],
    starterPrompt:
      "Find, outline, and count every [type the object names you want counted] in this photo and report the count and surface area for each.",
    itSpec: "Engine: Grounded SAM 2.1 (:3005, Apache-2.0) · Open-vocabulary pixel masks & area metrology",
  },
  {
    id: "visual-defect-damage-inspection",
    category: "PHOTOS_QUALITY",
    badge: "Quality & Claims Inspection",
    title: "Spot Visual Defects, Damage & Packaging Mistakes",
    subtitle:
      "Highlight cracks, scratches, stains, dents, leaks, or assembly errors on a visual heatmap—even if you don't have historical training photos of past defects.",
    icon: ShieldCheck,
    accentClass: "text-rose-400 bg-rose-500/15 ring-rose-500/40",
    useCases: [
      "Manufacturing QA: Catch surface scratches, weld cracks, solder burns, fabric tears, or missing components",
      "Logistics & Receiving: Flag crushed corners, water damage, or broken seals on incoming freight photos",
      "Insurance & Property: Localize hail, water, wall, or vehicle body damage across claim photo batches",
    ],
    acceptedFiles: "Single photo (.jpg, .png) OR a .zip folder of batch inspection photos",
    formatChecklist: [
      "Clear photo focused on the part, package, product, or surface you want inspected.",
      "Tell the Workbench what the object is (e.g., 'metal casing', 'glass bottle', 'painted panel') so it knows what a clean surface should look like.",
      "Upload a .zip folder of batch photos to automatically sort defective items from clean ones.",
    ],
    starterPrompt:
      "Inspect this photo for any surface defects, damage, cracks, or abnormalities and highlight the exact affected area on a visual heatmap.",
    itSpec: "Engine: Anomalib WinCLIP (:3004, Apache-2.0) · Zero-shot anomaly localization & interactive threshold slider",
  },
  {
    id: "single-photo-3d-tape-measure",
    category: "OPERATIONS_LAND",
    badge: "3D Spatial Measurement",
    title: "Measure Real-World 3D Distances & Depth from One Photo",
    subtitle:
      "Use any ordinary photo like a 3D laser tape measure—check distances in meters, clearance, depth, and surface angles without special 3D cameras.",
    icon: Ruler,
    accentClass: "text-sky-400 bg-sky-500/15 ring-sky-500/40",
    useCases: [
      "Verify whether new machinery, pallets, or furniture will fit through aisles, doorways, or loading bays",
      "Estimate room depth, wall dimensions, or material stockpile geometry from a single site visit photo",
      "Click any two points A and B right inside the interactive viewer to read the 3D distance in meters",
    ],
    acceptedFiles: "Standard camera or smartphone photo (.jpg, .png)",
    formatChecklist: [
      "One normal uncropped photo taken with a phone or digital camera (avoid extreme fisheye lenses).",
      "Keep both endpoints you want to measure visible inside the frame.",
    ],
    starterPrompt:
      "Reconstruct the 3D metric depth of this scene in meters so I can measure real-world distances between points.",
    itSpec: "Engine: Microsoft MoGe-2 (:3006, MIT/Apache-2.0) · Metric 3D point cloud, normals & interactive A-to-B tape measure",
  },
  {
    id: "calls-and-sound-inspection",
    category: "OPERATIONS_LAND",
    badge: "Voice Calls & Equipment Audio",
    title: "Transcribe Calls, Separate Speakers & Spot Abnormal Machine Sounds",
    subtitle:
      "Turn customer support calls, field voice notes, or equipment microphone recordings into speaker-labeled transcripts—while automatically flagging alarms, grinding bearings, leaks, or distressed calls.",
    icon: Mic,
    accentClass: "text-cyan-400 bg-cyan-500/15 ring-cyan-500/40",
    useCases: [
      "Customer Support & Sales QA: Transcribe English or Spanish phone calls, separate Agent vs. Caller, and search across hundreds of calls by keyword or customer frustration",
      "Industrial & Facility Maintenance: Listen to motor, turbine, pump, or valve recordings to catch alarms, grinding friction, or air/steam leaks with exact timestamps",
      "Field Dispatch & Compliance: Convert technician voice memos into structured rows ready for Excel export",
    ],
    acceptedFiles: "Audio files (.wav, .mp3, .m4a, .flac, .ogg) OR a .zip folder of many recordings",
    formatChecklist: [
      "Upload any standard phone call recording, voice memo, or microphone clip (.wav, .mp3, .m4a, .flac).",
      "Works on both 2-channel stereo call recordings and single-microphone recordings.",
      "Have a folder of 200 weekly support calls? Zip them into one .zip file and run them together in Bulk Processing.",
    ],
    starterPrompt:
      "Transcribe this recording with separate speakers, flag any alarms, abnormal equipment sounds, or distressed moments with exact timestamps, and summarize the key action items.",
    itSpec: "Engine: OpenAI Whisper-Large-v3-Turbo (MIT) + LAION CLAP (:3010, Apache-2.0) · 99 languages · Private local execution",
  },
  {
    id: "operations-incident-root-cause",
    category: "OPERATIONS_LAND",
    badge: "Operations & Root-Cause",
    title: "Catch Operational Outages Early & Pinpoint What Broke First",
    subtitle:
      "Monitor 2 to 50 business, IT, or equipment metrics together over time—separating harmless daily cycles from real incidents and identifying which metric triggered a failure.",
    icon: Activity,
    accentClass: "text-orange-400 bg-orange-500/15 ring-orange-500/40",
    useCases: [
      "E-Commerce & Finance: Spot checkout drop-offs or payment failures and trace whether database lag, gateway latency, or traffic caused it",
      "Industrial & Fleet: Watch pump pressures, cold-chain fridge temperatures, power draw, and vibration to catch failing equipment early",
      "Store & Supply Chain Ops: Detect sudden regional order or fulfillment anomalies across dozens of KPIs",
    ],
    acceptedFiles: "Excel exported as .csv (or .parquet)",
    formatChecklist: [
      "One Timestamp column recorded at consistent intervals (every minute, 5 minutes, hour, or day).",
      "Two or more numeric columns representing the metrics tracked side by side over that period.",
      "Include normal historical operating rows before the incident window so the system learns normal co-movement.",
    ],
    starterPrompt:
      "Scan all tracked metrics in this sheet to detect when the operational incident started, ignore normal recurring cycles, and rank which metric broke first as the root cause.",
    templateFilename: "template_operations_metrics_root_cause.csv",
    templateCsvContent:
      "Timestamp,Orders_Per_Min,Payment_Gateway_Delay_ms,Database_Wait_ms,Checkout_Failure_Pct\n" +
      "2026-12-01 09:00:00,140,85,4,0.2\n" +
      "2026-12-01 09:01:00,144,88,5,0.2\n" +
      "2026-12-01 09:02:00,139,84,4,0.1\n" +
      "2026-12-01 09:03:00,141,310,95,0.4\n" +
      "2026-12-01 09:04:00,138,640,240,4.8\n" +
      "2026-12-01 09:05:00,136,890,380,11.2\n",
    itSpec: "Engine: Datadog Toto-Open-Base-1.0 (:3007, Apache-2.0) · Multivariate tail probability & lead-lag root-cause ranking",
  },
  {
    id: "satellite-land-crop-monitoring",
    category: "OPERATIONS_LAND",
    badge: "Land, Forestry & Agriculture",
    title: "Monitor Crops, Forests, Floods & Sites via Satellite",
    subtitle:
      "Measure exact disturbed hectares across farmland, timberland, mines, or infrastructure corridors—seeing infrared moisture and canopy shifts invisible to normal photos.",
    icon: Globe,
    accentClass: "text-lime-400 bg-lime-500/15 ring-lime-500/40",
    useCases: [
      "Measure exact hectares of wildfire burn damage, illegal logging, or storm blowdown—even under light smoke",
      "Track crop vigor loss, drought stress, or irrigation failure across large agricultural parcels",
      "Audit flooding extent or land-clearing progress across 1 to 4 satellite dates",
    ],
    acceptedFiles: "Multi-band satellite .tif / .tiff (6-band Sentinel-2 / Landsat GeoTIFF)",
    formatChecklist: [
      "A 6-band satellite GeoTIFF (.tif) containing Blue, Green, Red, Near-Infrared (NIR), SWIR 1, and SWIR 2 bands.",
      "Can be a single satellite date or 2 to 4 passes stacked over time for before-vs-after change detection.",
    ],
    starterPrompt:
      "Analyze this satellite file to map any surface, crop, or forest disturbance on the latest pass and calculate the total affected area in hectares.",
    itSpec: "Engine: NASA/IBM Prithvi-EO-2.0-300M (:3009, Apache-2.0) · 16-bit 6-band spatiotemporal counterfactuals",
  },
  {
    id: "private-software-and-data-engineering-studio",
    category: "ALL",
    badge: "Private Coding & Data Engineering",
    title: "Debug Internal Codebases, Build Data Pipelines & Verify Tests Inside Your Private Network",
    subtitle:
      "Give developers and data engineers a dedicated 30B open-source coding specialist (upgradeable in 1 setting to 80B or 480B) that indexes full .zip repositories, fixes bugs, verifies unit tests in a local sandbox, and never leaks proprietary IP.",
    icon: Code2,
    accentClass: "text-indigo-400 bg-indigo-500/15 ring-indigo-500/40",
    useCases: [
      "Multi-File Repository Bug Fixing: Upload a .zip codebase with failing tests—the engine maps cross-file imports, patches the root cause, and runs pytest before showing you the diff",
      "Private SQL, Polars & ERP Integrations: Generate ready-to-run Python/TypeScript scripts wired directly to your @MyData schemas and /v1/serve/{slug} live APIs",
      "1-Setting Hardware Scaling: Runs 4-bit Qwen3-Coder-30B-A3B on a single 24GB GPU (auto-paging idle models) and scales to 80B or 480B on multi-GPU servers",
    ],
    acceptedFiles: "Codebase .zip folders, source files (.py, .sql, .ts, .tsx, .js, .rs, .go, .yaml), OR no file for brand-new scripts",
    formatChecklist: [
      "Zip a project folder (including its tests/ folder if available) or attach a single .py / .sql / .ts file—or start with no file to generate a new tool + unit tests from scratch.",
      "Review colorized side-by-side diffs, inspect the sandbox pytest log, and download the patched .zip repo in 1 click.",
    ],
    starterPrompt:
      "Index this code repository, fix all bugs causing unit test or edge-case failures, verify that the entire pytest suite passes in the sandbox, and explain each diff.",
    itSpec: "Engine: Qwen3-Coder-30B-A3B-Instruct 4-bit AWQ (:3015, Apache-2.0) + Auto GPU-1 VRAM Offload + 1-Var 80B/480B Upgrade + Isolated AST/pytest Sandbox",
  },
  {
    id: "multi-step-automations-and-live-apis",
    category: "ALL",
    badge: "Automations, Live APIs & Data Health",
    title: "Chain Multi-Step Workflows, Publish Live APIs & Catch Bad Data Early",
    subtitle:
      "Connect multiple tasks into a single repeatable button (like Extract Invoice PDF -> Filter High Charges, or Optimal Budget Plan -> Supplier Order Sheet) and connect Excel, Zapier, or your ERP with 1-click live links.",
    icon: GitBranch,
    accentClass: "text-cyan-400 bg-cyan-500/15 ring-cyan-500/40",
    useCases: [
      "Multi-Step Workflows: Run 2–4 steps automatically so raw files turn directly into filtered, action-ready spreadsheets",
      "1-Click Live Integration Links: Generate a private API key so Excel PowerQuery, Zapier, Make, or internal software can score new rows anytime",
      "Automatic Data Shift Shield: Get a plain-English warning if a new weekly spreadsheet arrives with shifted units, missing columns, or blank cells",
    ],
    acceptedFiles: "Any supported file (.csv, .pdf, .jpg, .wav, .mp4, .zip) or live JSON webhook rows",
    formatChecklist: [
      "Open the Automations tab in the left menu and click + Seed 2 Business Automations to test a multi-step flow immediately.",
      "Click Publish as Live API on any Saved Predictor or Automation to get ready-to-paste Excel/CSV and webhook commands.",
    ],
    starterPrompt:
      "Check this incoming file for any unusual data shifts and run our multi-step workflow to produce a filtered action table.",
    itSpec: "Engine: Sequential Parquet DAG Runner + SHA-256 API-Key /v1/serve/{slug} Webhooks + Quartile PSI Data Drift Shield",
  },
  {
    id: "bulk-folders-and-reusable-predictors",
    category: "ALL",
    badge: "Scale & Weekly Reuse",
    title: "Process Hundreds of Files in Bulk & Save Reusable Predictors",
    subtitle:
      "Move beyond one-file tests: process entire .zip folders of photos or PDFs in parallel, and save any spreadsheet setup once to score new weekly files in one click.",
    icon: FolderArchive,
    accentClass: "text-teal-400 bg-teal-500/15 ring-teal-500/40",
    useCases: [
      "Bulk Processing Tab: Upload one .zip folder with 500 warehouse photos or 300 PDFs -> get one master summary spreadsheet + a visual gallery filterable by score or count",
      "Saved Predictors Tab: Save your historical labeled spreadsheet once -> next Monday, upload a fresh file of new applicants (with no outcome column) and download predictions in seconds",
      "My Data Tab: Save plain-English business rules on any company dataset (e.g., 'Ignore test orders under $10') so every future analysis follows your rules automatically",
    ],
    acceptedFiles: ".zip folders for bulk files · Saved .csv / .zip datasets for weekly reuse",
    formatChecklist: [
      "For Bulk Processing: Put all .jpg/.png photos, .pdf documents, or .tif tiles into a standard .zip folder and open Bulk Processing.",
      "For Weekly Reuse: Open Saved Predictors -> click Save New Predictor on your historical dataset -> click Score New Unlabeled Batch anytime.",
    ],
    starterPrompt:
      "Process every file inside this ZIP archive in bulk and give me a summary table of all flagged or outlier items.",
    itSpec: "Engine: High-speed local disk pre-staging + parallel batch queue -> unified SQL ledger & visual contact sheet",
  },
];

const QUICK_ADVISOR_QUESTIONS = [
  "I have an Excel list of past invoices and want to predict which new clients might pay late. How should I format my sheet?",
  "Can I count pallets and boxes across 300 warehouse photos at once, or only one photo at a time?",
  "We receive 150 supplier PDF invoices every week. How can I pull all line items into Excel?",
  "Our customer data is split across 3 separate CSV exports (Customers, Orders, Support Tickets). Do I need to merge them first?",
];

const FILTER_TABS: { id: CategoryFilter; label: string }[] = [
  { id: "ALL", label: "All Solutions (17)" },
  { id: "SALES_RISK", label: "Sales, Risk & Pricing" },
  { id: "FORECASTING", label: "Forecasting & Inventory" },
  { id: "DOCUMENTS", label: "Invoices, PDFs & Forms" },
  { id: "PHOTOS_QUALITY", label: "Photos, Counting & Quality" },
  { id: "OPERATIONS_LAND", label: "Operations, 3D & Land" },
];

export default function CommercialSolutionsHomePage() {
  const router = useRouter();
  const [category, setCategory] = useState<CategoryFilter>("ALL");
  const [showItSpecs, setShowItSpecs] = useState<boolean>(false);

  // Business Solution Advisor chat state
  const [chatHistory, setChatHistory] = useState<
    (AdvisorChatTurn & { suggestedPrompt?: string | null })[]
  >([
    {
      role: "assistant",
      content:
        "Hello! Tell me what business task you want to solve—or what kind of spreadsheets, PDFs, or photos you have—and I will tell you **which tool fits** and **exactly how to format your file** in plain English (or Spanish).",
    },
  ]);
  const [chatInput, setChatInput] = useState<string>("");
  const [chatBusy, setChatBusy] = useState<boolean>(false);
  const chatBottomRef = useRef<HTMLDivElement | null>(null);

  const visibleCards = useMemo(() => {
    if (category === "ALL") return CAPABILITIES;
    return CAPABILITIES.filter((c) => c.category === category || c.category === "ALL");
  }, [category]);

  const handleDownloadCsvTemplate = (filename: string, csvText: string) => {
    const blob = new Blob([csvText], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", filename);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
  };

  const handleLaunchInWorkbench = (starterPrompt: string) => {
    sessionStorage.setItem("rampage_advisor_prefill_prompt", starterPrompt);
    router.push("/workbench");
  };

  const submitAdvisorQuestion = async (questionText: string) => {
    const q = questionText.trim();
    if (!q || chatBusy) return;
    const priorTurns: AdvisorChatTurn[] = chatHistory.map((m) => ({
      role: m.role,
      content: m.content,
    }));
    setChatHistory((prev) => [...prev, { role: "user", content: q }]);
    setChatInput("");
    setChatBusy(true);

    try {
      const res = await sendAdvisorChat(q, priorTurns);
      setChatHistory((prev) => [
        ...prev,
        {
          role: "assistant",
          content: res.reply,
          suggestedPrompt: res.suggested_workbench_prompt,
        },
      ]);
      setTimeout(() => chatBottomRef.current?.scrollIntoView({ behavior: "smooth" }), 80);
    } catch (err: any) {
      setChatHistory((prev) => [
        ...prev,
        {
          role: "assistant",
          content:
            "I could not reach the local Advisor service right now. Check that the platform services are running or jump directly into the Workbench.",
        },
      ]);
    } finally {
      setChatBusy(false);
    }
  };

  return (
    <div className="flex h-full w-full flex-col overflow-hidden bg-slate-950 lg:flex-row">
      {/* LEFT 65%: Commercial Capability Playbook & File Formatting Guide */}
      <div className="flex-1 overflow-y-auto border-b border-slate-800 p-6 lg:border-b-0 lg:border-r">
        {/* Hero Orientation Card */}
        <div className="rounded-2xl border border-emerald-500/30 bg-gradient-to-br from-emerald-950/35 via-slate-900/90 to-slate-900 p-5 shadow-xl">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="max-w-2xl">
              <div className="inline-flex items-center gap-1.5 rounded-full bg-emerald-500/15 px-3 py-1 text-[11px] font-semibold text-emerald-300 ring-1 ring-emerald-500/30">
                <Compass className="h-3.5 w-3.5" />
                Welcome · Start Here — Zero Technical Background Required
              </div>
              <h1 className="mt-2.5 text-2xl font-bold tracking-tight text-white">
                Turn Company Spreadsheets, PDFs &amp; Photos Into Instant Decisions
              </h1>
              <p className="mt-1.5 text-xs leading-relaxed text-slate-300">
                You don&apos;t need to know anything about machine learning, coding, or cloud setup. Pick what you want to solve below, check the simple file format guide (or download a ready-to-fill Excel/CSV template), and drop your file into the <strong>Workbench</strong>.
              </p>
            </div>

            <div className="flex flex-col items-end gap-2">
              <button
                type="button"
                onClick={() => router.push("/workbench")}
                className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2.5 text-xs font-bold text-white shadow-lg transition hover:bg-emerald-500"
              >
                Open Workbench
                <ArrowRight className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setShowItSpecs((v) => !v)}
                className="text-[11px] text-slate-400 underline decoration-slate-700 underline-offset-2 hover:text-slate-200"
              >
                {showItSpecs ? "Hide IT & Engine Specs" : "Show IT & Privacy Specs"}
              </button>
            </div>
          </div>

          {/* 3-Step Visual Journey */}
          <div className="mt-5 grid grid-cols-1 gap-3 border-t border-slate-800/80 pt-4 sm:grid-cols-3">
            <div className="rounded-xl bg-slate-950/65 p-3">
              <div className="text-[11px] font-bold text-emerald-400">STEP 1 · PREPARE FILE</div>
              <div className="mt-0.5 text-xs font-semibold text-white">
                Use Standard Business Files
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Regular CSV spreadsheets from Excel, PDF invoices, phone/camera photos, or a .zip folder.
              </div>
            </div>

            <div className="rounded-xl bg-slate-950/65 p-3">
              <div className="text-[11px] font-bold text-cyan-400">STEP 2 · ASK IN PLAIN WORDS</div>
              <div className="mt-0.5 text-xs font-semibold text-white">
                Get Visual Reports &amp; Tables
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Drop your file in Workbench, state what you need, and inspect interactive charts or download Excel-ready CSVs.
              </div>
            </div>

            <div className="rounded-xl bg-slate-950/65 p-3">
              <div className="text-[11px] font-bold text-amber-400">STEP 3 · SCALE WEEKLY</div>
              <div className="mt-0.5 text-xs font-semibold text-white">
                Run Bulk Folders &amp; Reuse
              </div>
              <div className="mt-0.5 text-[11px] text-slate-400">
                Process hundreds of files at once in <strong>Bulk Processing</strong> or save setups in <strong>Saved Predictors</strong>.
              </div>
            </div>
          </div>
        </div>

        {/* Filter by Business Goal */}
        <div className="mt-5 flex flex-wrap items-center gap-1.5">
          {FILTER_TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              onClick={() => setCategory(t.id)}
              className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                category === t.id
                  ? "bg-emerald-500/20 text-emerald-200 ring-1 ring-emerald-500/50"
                  : "bg-slate-900 text-slate-400 hover:bg-slate-800/80 hover:text-slate-200"
              }`}
            >
              {t.label}
            </button>
          ))}
        </div>

        {/* Capability Cards Grid */}
        <div className="mt-4 space-y-4 pb-8">
          {visibleCards.map((cap) => {
            const Icon = cap.icon;
            return (
              <div
                key={cap.id}
                className="rounded-2xl border border-slate-800/90 bg-slate-900/55 p-5 transition hover:border-slate-700"
              >
                <div className="flex flex-wrap items-start justify-between gap-3">
                  <div className="flex items-start gap-3">
                    <div
                      className={`mt-0.5 flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ring-1 ${cap.accentClass}`}
                    >
                      <Icon className="h-5 w-5" />
                    </div>
                    <div>
                      <span className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                        {cap.badge}
                      </span>
                      <h2 className="text-base font-bold text-white">{cap.title}</h2>
                      <p className="mt-1 max-w-2xl text-xs text-slate-300">{cap.subtitle}</p>
                    </div>
                  </div>

                  <div className="flex flex-wrap items-center gap-2">
                    {cap.templateFilename && cap.templateCsvContent && (
                      <button
                        type="button"
                        onClick={() =>
                          handleDownloadCsvTemplate(cap.templateFilename!, cap.templateCsvContent!)
                        }
                        className="inline-flex items-center gap-1.5 rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs font-medium text-slate-200 hover:border-cyan-400"
                      >
                        <Download className="h-3.5 w-3.5 text-cyan-400" />
                        Example CSV Template
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => handleLaunchInWorkbench(cap.starterPrompt)}
                      className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600/90 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                    >
                      Start in Workbench
                      <ArrowUpRight className="h-3.5 w-3.5" />
                    </button>
                  </div>
                </div>

                {/* Two-Column Detail: Business Examples vs Exact File Format */}
                <div className="mt-4 grid grid-cols-1 gap-3 border-t border-slate-800/80 pt-3.5 md:grid-cols-2">
                  <div className="rounded-xl bg-slate-950/60 p-3.5">
                    <div className="text-[11px] font-bold uppercase tracking-wider text-emerald-400">
                      Examples of What You Can Solve
                    </div>
                    <ul className="mt-2 space-y-1.5 text-xs text-slate-300">
                      {cap.useCases.map((u, i) => (
                        <li key={i} className="flex items-start gap-2">
                          <CheckCircle2 className="mt-0.5 h-3.5 w-3.5 shrink-0 text-emerald-400" />
                          <span>{u}</span>
                        </li>
                      ))}
                    </ul>
                  </div>

                  <div className="rounded-xl bg-slate-950/60 p-3.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-[11px] font-bold uppercase tracking-wider text-cyan-400">
                        What File to Upload
                      </span>
                      <span className="rounded bg-slate-800 px-2 py-0.5 font-mono text-[10px] text-amber-300">
                        {cap.acceptedFiles}
                      </span>
                    </div>
                    <ul className="mt-2 space-y-1.5 text-xs text-slate-300">
                      {cap.formatChecklist.map((f, i) => (
                        <li key={i} className="flex items-start gap-2">
                          <span className="mt-0.5 font-mono text-[11px] font-bold text-cyan-400">
                            {i + 1}.
                          </span>
                          <span>{f}</span>
                        </li>
                      ))}
                    </ul>
                  </div>
                </div>

                {showItSpecs && (
                  <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950 px-3 py-1.5 font-mono text-[11px] text-slate-400">
                    IT / Governance Note: {cap.itSpec} · 100% of files stay inside your private storage bucket.
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>

      {/* RIGHT 35%: Sticky Zero-Jargon LLM "Business Solution Advisor" Chat */}
      <div className="flex h-[460px] w-full shrink-0 flex-col bg-slate-950 lg:h-full lg:w-[410px] xl:w-[450px]">
        {/* Advisor Header */}
        <div className="border-b border-slate-800 bg-slate-900/75 px-5 py-4">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-cyan-500/15 text-cyan-300 ring-1 ring-cyan-500/40">
              <Bot className="h-5 w-5" />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-bold text-white">Business Solution Advisor</h2>
                <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                  Plain-Language Guide
                </span>
              </div>
              <p className="text-[11px] text-slate-400">
                Ask what you can automate or how to organize your spreadsheets, PDFs, or photo folders.
              </p>
            </div>
          </div>
        </div>

        {/* Starter Question Pills */}
        <div className="border-b border-slate-800/80 bg-slate-950 px-4 py-2.5">
          <div className="mb-1.5 flex items-center gap-1 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
            <HelpCircle className="h-3 w-3 text-cyan-400" />
            Common Questions (Click to Ask)
          </div>
          <div className="flex flex-col gap-1.5">
            {QUICK_ADVISOR_QUESTIONS.map((q, idx) => (
              <button
                key={idx}
                type="button"
                disabled={chatBusy}
                onClick={() => submitAdvisorQuestion(q)}
                className="truncate rounded-lg border border-slate-800 bg-slate-900/70 px-2.5 py-1.5 text-left text-[11px] text-slate-300 transition hover:border-cyan-500/50 hover:text-white disabled:opacity-50"
              >
                “{q}”
              </button>
            ))}
          </div>
        </div>

        {/* Conversation Messages */}
        <div className="flex-1 space-y-3 overflow-y-auto p-4">
          {chatHistory.map((turn, idx) => (
            <div
              key={idx}
              className={`flex flex-col ${
                turn.role === "user" ? "items-end" : "items-start"
              }`}
            >
              <div
                className={`max-w-[92%] whitespace-pre-wrap rounded-2xl px-3.5 py-2.5 text-xs leading-relaxed ${
                  turn.role === "user"
                    ? "bg-emerald-600 text-white"
                    : "border border-slate-800 bg-slate-900/90 text-slate-200"
                }`}
              >
                {turn.content}
              </div>

              {turn.suggestedPrompt && (
                <button
                  type="button"
                  onClick={() => handleLaunchInWorkbench(turn.suggestedPrompt!)}
                  className="mt-1.5 inline-flex items-center gap-1.5 rounded-xl border border-emerald-500/50 bg-emerald-950/40 px-3 py-1.5 text-[11px] font-semibold text-emerald-300 transition hover:bg-emerald-600 hover:text-white"
                >
                  <Sparkles className="h-3.5 w-3.5" />
                  Try This Setup in Workbench
                  <ArrowUpRight className="h-3.5 w-3.5" />
                </button>
              )}
            </div>
          ))}

          {chatBusy && (
            <div className="inline-flex items-center gap-2 rounded-xl border border-slate-800 bg-slate-900/70 px-3 py-2 text-xs text-cyan-300">
              <Sparkles className="h-3.5 w-3.5 animate-spin" />
              Preparing plain-English recommendation &amp; file checklist...
            </div>
          )}
          <div ref={chatBottomRef} />
        </div>

        {/* Chat Composer */}
        <form
          onSubmit={(e) => {
            e.preventDefault();
            submitAdvisorQuestion(chatInput);
          }}
          className="border-t border-slate-800 bg-slate-900/60 p-3"
        >
          <div className="flex items-end gap-2">
            <textarea
              rows={2}
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  submitAdvisorQuestion(chatInput);
                }
              }}
              placeholder="Describe your business problem or ask how to format your files..."
              className="flex-1 resize-none rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
            />
            <button
              type="submit"
              disabled={chatBusy || !chatInput.trim()}
              className="inline-flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-cyan-600 text-white transition hover:bg-cyan-500 disabled:opacity-40"
            >
              <Send className="h-4 w-4" />
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
