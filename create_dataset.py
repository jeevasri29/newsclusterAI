"""
Dataset Creation Script for News Article Clustering
Generates a synthetic labeled dataset for training TF-IDF + KMeans model
"""

import pandas as pd
import os

# ─────────────────────────────────────────────
# Raw news-style sentences per category
# ─────────────────────────────────────────────

sports_articles = [
    "The football team won the championship after an intense final match in overtime.",
    "Manchester United defeated Arsenal in a thrilling Premier League derby last night.",
    "The Olympic sprinter broke the world record in the 100 meters event at Paris.",
    "Cricket team India won the World Cup defeating Australia by six wickets.",
    "LeBron James scored 40 points leading Lakers to a dramatic NBA playoff victory.",
    "Tennis star Novak Djokovic reached his 10th Wimbledon final defeating Medvedev.",
    "The baseball pitcher threw a perfect game for the first time in ten years.",
    "Real Madrid clinched the Champions League title beating Bayern Munich 3-2.",
    "Swimmer Michael Phelps retired with 23 Olympic gold medals in swimming history.",
    "Roger Federer announced his retirement after 20 Grand Slam titles in tennis.",
    "The FIFA World Cup 2026 will be hosted across United States Canada and Mexico.",
    "Boston Celtics won the NBA Finals defeating Miami Heat in seven exciting games.",
    "Formula One driver Max Verstappen won his fourth consecutive world championship.",
    "Rafael Nadal struggled with injuries but returned to compete at Roland Garros.",
    "The Super Bowl halftime show attracted over 100 million television viewers worldwide.",
    "Virat Kohli scored his 50th ODI century breaking a long-standing batting record.",
    "Serena Williams won her final Grand Slam tournament before announcing retirement.",
    "The Tour de France cyclists battled extreme heat in the Alps mountain stages.",
    "Golden State Warriors drafted a promising point guard in the NBA first round.",
    "Pakistan defeated England in a high-scoring T20 cricket match at Lords stadium.",
    "The rugby world cup final saw New Zealand defeat South Africa by three points.",
    "Tiger Woods made a miraculous comeback after multiple back surgeries and recovery.",
    "Olympic gymnast Simone Biles won four gold medals at the Paris Olympics event.",
    "Chelsea football club signed a new striker for a record breaking transfer fee.",
    "The marathon world record was broken by an Ethiopian runner in Berlin Germany.",
    "NBA draft lottery results shocked basketball fans with unexpected top pick choices.",
    "Badminton player PV Sindhu won gold at the Commonwealth Games in Birmingham.",
    "Hockey team Netherlands won Olympic gold defeating Argentina in penalty shootout.",
    "Jesse Owens legacy was celebrated at the anniversary of the 1936 Berlin Olympics.",
    "The cricket board announced a new series schedule between India and England teams.",
]

technology_articles = [
    "Apple unveiled the new iPhone with advanced artificial intelligence chip features.",
    "Google released its latest AI model Gemini Ultra surpassing GPT-4 benchmarks.",
    "Tesla launched full self-driving software update to all electric vehicle owners.",
    "Microsoft acquired a leading AI startup for 10 billion dollars expanding cloud services.",
    "Meta announced layoffs affecting 10000 employees while focusing on metaverse development.",
    "ChatGPT reached 100 million users in just two months becoming fastest growing app.",
    "SpaceX successfully launched Starship completing the first full orbital test flight.",
    "Samsung unveiled foldable smartphone with improved hinge and display technology.",
    "NVIDIA stock surged 200 percent due to surging demand for AI computing chips.",
    "Amazon Web Services launched new quantum computing service for enterprise clients.",
    "OpenAI released GPT-5 with multimodal reasoning and code generation capabilities.",
    "Cybersecurity researchers discovered a critical vulnerability affecting millions of devices.",
    "The European Union passed strict AI regulations requiring transparency and accountability.",
    "Apple Vision Pro mixed reality headset received positive reviews from early adopters.",
    "Scientists developed a new battery technology that charges smartphones in 5 minutes.",
    "Google DeepMind AI solved complex protein folding problems advancing medical research.",
    "Twitter rebranded to X under Elon Musk while facing multiple policy controversies.",
    "Intel announced new processor architecture improving performance by 40 percent efficiency.",
    "Quantum computers achieved breakthrough solving problems classical computers cannot handle.",
    "Startup developed AI tool that generates full applications from plain English descriptions.",
    "NASA partnered with SpaceX for Artemis moon mission using new rocket technology.",
    "Blockchain technology adoption grew in supply chain management and financial services.",
    "Virtual reality headsets became more affordable bringing immersive gaming to consumers.",
    "Autonomous vehicle companies expanded testing in major cities across the United States.",
    "Cloud computing spending exceeded 1 trillion dollars globally for the first time.",
    "AI generated images raised copyright concerns prompting new legal frameworks worldwide.",
    "5G network expansion accelerated enabling faster connectivity in rural and urban areas.",
    "Tech giants invested billions in nuclear energy to power AI data center demands.",
    "Humanoid robots from Boston Dynamics and Figure AI entered commercial deployment phase.",
    "Semiconductor shortage eased as new chip factories opened in US Taiwan and Germany.",
]

politics_articles = [
    "The president signed a new climate change bill after months of congressional debate.",
    "Congress passed the infrastructure spending bill allocating billions for roads and bridges.",
    "The prime minister resigned amid growing corruption scandal and lack of party confidence.",
    "United Nations held emergency summit addressing humanitarian crisis in conflict zones.",
    "Supreme Court issued landmark ruling on voting rights affecting millions of Americans.",
    "NATO member countries agreed to increase defense spending to meet alliance commitments.",
    "G7 leaders discussed global economic challenges inflation and supply chain disruptions.",
    "Senate confirmed new cabinet secretary following lengthy bipartisan confirmation hearings.",
    "Presidential election results were certified after weeks of legal challenges and recounts.",
    "European Parliament voted to strengthen border controls amid migration policy debates.",
    "Trade war tensions escalated as tariffs were imposed on billions in imported goods.",
    "World leaders gathered for COP30 climate summit pledging carbon neutrality commitments.",
    "The opposition party won parliamentary majority in a historic election landslide victory.",
    "Foreign minister held diplomatic talks to ease military tensions along disputed border.",
    "Governor declared state of emergency following natural disaster requesting federal aid.",
    "Diplomatic relations were restored between two nations after decades of political hostility.",
    "International sanctions were imposed on the regime following human rights violations report.",
    "New immigration policy announced affecting visa rules and asylum seeker procedures.",
    "The senator introduced healthcare reform legislation expanding coverage to uninsured citizens.",
    "Political protests erupted in capital city demanding government accountability and transparency.",
    "White House announced new executive order on artificial intelligence regulation and safety.",
    "Referendum results showed majority support for independence in the disputed territory.",
    "Central bank governor testified before parliament on inflation interest rate decisions.",
    "Foreign aid package approved to support war-affected regions with food and medicine.",
    "Municipal elections showed shift in voter preferences toward independent candidates nationwide.",
    "Ambassador was expelled amid diplomatic row over espionage allegations and spy claims.",
    "Prime minister called snap elections after losing parliamentary vote of no confidence.",
    "Corruption trial of former leader dominated political headlines for weeks in capital.",
    "New education reform bill sparked nationwide debate among teachers parents and officials.",
    "The defense minister outlined new military strategy amid growing regional security threats.",
]

health_articles = [
    "Scientists developed a new vaccine that shows 95 percent efficacy against the virus.",
    "WHO declared monkeypox a global health emergency requiring international coordinated response.",
    "Research found Mediterranean diet significantly reduces risk of heart disease and stroke.",
    "New cancer drug received FDA approval after successful clinical trials in patients.",
    "Mental health crisis among teenagers worsened with rising anxiety depression and loneliness.",
    "Hospital systems implemented AI diagnostic tools improving early disease detection rates.",
    "Antibiotic resistance emerged as a major global health threat requiring urgent action.",
    "Study showed regular exercise reduces dementia risk by 35 percent in older adults.",
    "Pharmaceutical company Pfizer reported positive results for its new obesity treatment drug.",
    "Telemedicine services expanded dramatically making healthcare accessible to remote communities.",
    "Sleep deprivation linked to increased risk of diabetes obesity and cardiovascular disease.",
    "Medical researchers discovered a new gene therapy technique for treating rare genetic disorders.",
    "Pandemic preparedness plans updated worldwide following lessons learned from COVID-19 outbreak.",
    "Sugar consumption taxes implemented in multiple countries to combat childhood obesity epidemic.",
    "Brain stimulation therapy showed promising results for treatment-resistant depression patients.",
    "Organ transplant waiting lists shrank as 3D bioprinting technology advanced significantly.",
    "Global malaria deaths declined following distribution of new long-lasting insecticide nets.",
    "Gut microbiome research revealed connections between intestinal bacteria and mental health.",
    "Wearable health devices grew in popularity monitoring heart rate blood oxygen and sleep.",
    "Childhood vaccination rates dropped causing resurgence of measles and other preventable diseases.",
]

business_articles = [
    "Stock markets reached all-time highs driven by strong corporate earnings and investor optimism.",
    "Federal Reserve raised interest rates again to combat persistent inflation pressures nationwide.",
    "Startup raised 500 million dollars in Series D funding to expand global operations.",
    "Amazon reported record holiday sales with over 1 billion items ordered worldwide.",
    "Cryptocurrency market experienced major correction wiping out billions in investor wealth.",
    "Oil prices surged amid Middle East tensions disrupting global energy supply chains.",
    "Major airline declared bankruptcy citing rising fuel costs and reduced passenger demand.",
    "Merger between two pharmaceutical giants created the worlds largest drug company entity.",
    "Supply chain disruptions eased as shipping costs normalized after years of inflationary pressures.",
    "Real estate market slowed significantly as mortgage rates reached highest level in decades.",
    "Billionaire investor Warren Buffett announced major stake in energy sector companies.",
    "Tech sector layoffs continued as companies focused on profitability over growth strategies.",
    "Global trade volumes declined amid geopolitical tensions and protectionist trade policies.",
    "New startup unicorn achieved 1 billion valuation within just 18 months of founding.",
    "Inflation rate fell to 2 percent meeting central bank target for the first time.",
    "Electric vehicle sales crossed 10 percent of total global automobile sales milestone.",
    "Luxury goods market boomed despite economic slowdown driven by wealthy consumer spending.",
    "Remote work policies divided companies with some mandating return to office full time.",
    "Gold prices reached record high as investors sought safe haven assets amid uncertainty.",
    "Retail giant Target reported declining sales due to reduced consumer discretionary spending.",
]

# ─────────────────────────────────────────────
# Assemble DataFrame
# ─────────────────────────────────────────────

data = {
    "text": (
        sports_articles
        + technology_articles
        + politics_articles
        + health_articles
        + business_articles
    ),
    "category": (
        ["Sports"] * len(sports_articles)
        + ["Technology"] * len(technology_articles)
        + ["Politics"] * len(politics_articles)
        + ["Health"] * len(health_articles)
        + ["Business"] * len(business_articles)
    ),
}

df = pd.DataFrame(data)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

os.makedirs("dataset", exist_ok=True)
df.to_csv("news.csv", index=False)

print(f"✅ Dataset created: {len(df)} articles")
print(df["category"].value_counts())
print("\nSample:")
print(df.head(3))
