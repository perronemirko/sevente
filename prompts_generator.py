import pypandoc

categories = {
"Matematica e ragionamento quantitativo": [
"equazioni diofantee", "successioni ricorsive", "serie numeriche", "integrali definiti", "integrali impropri",
"matrici e determinanti", "autovalori e autovettori", "spazi vettoriali", "geometria analitica nello spazio",
"circonferenze e tangenti", "coniche", "numeri complessi", "logaritmi", "esponenziali", "limiti notevoli",
"continuità delle funzioni", "teorema di Rolle", "teorema di Lagrange", "ottimizzazione vincolata",
"programmazione lineare", "grafi e cammini minimi", "alberi decisionali", "teoria dei giochi", "logica proposizionale",
"logica dei predicati", "dimostrazioni per assurdo", "aritmetica modulare", "codici di errore", "interpolazione polinomiale",
"metodo di Newton", "metodo di bisezione", "regressione lineare", "correlazione statistica", "intervalli di confidenza",
"test di ipotesi", "distribuzione normale", "distribuzione binomiale", "campionamento statistico", "analisi combinatoria"
],
"Fisica e astronomia": [
"moto armonico semplice", "oscillazioni smorzate", "urti elastici", "conservazione della quantità di moto",
"lavoro ed energia", "momento angolare", "equilibrio dei corpi rigidi", "pressione idrostatica", "principio di Archimede",
"equazione di Bernoulli", "onde sonore", "effetto Doppler", "interferenza luminosa", "diffrazione",
"polarizzazione della luce", "lenti convergenti", "specchi sferici", "circuiti in corrente continua",
"leggi di Kirchhoff", "campo magnetico", "induzione elettromagnetica", "trasformatori", "termodinamica",
"entropia", "gas ideali", "cambiamenti di stato", "radioattività", "decadimento esponenziale",
"spettro elettromagnetico", "esopianeti", "stelle variabili", "diagramma Hertzsprung-Russell", "materia oscura",
"onde gravitazionali", "radiazione cosmica di fondo", "espansione dell'universo", "missioni spaziali",
"strumenti di osservazione astronomica", "maree", "meteoriti e comete"
],
"Chimica e scienze dei materiali": [
"legame ionico", "legame covalente", "legame metallico", "geometria molecolare", "polarità delle molecole",
"bilanciamento delle reazioni", "stechiometria", "reagente limitante", "concentrazione molare", "diluizioni",
"pH e soluzioni tampone", "equilibrio chimico", "principio di Le Chatelier", "cinetica chimica",
"energia di attivazione", "catalizzatori", "ossidoriduzione", "pile elettrochimiche", "elettrolisi",
"solubilità", "precipitazione", "distillazione", "cromatografia", "polimeri", "plastiche biodegradabili",
"corrosione dei metalli", "leghe metalliche", "ceramiche tecniche", "materiali compositi", "nanomateriali",
"chimica verde", "combustibili", "celle a combustibile", "tensioattivi", "saponi e detergenti",
"additivi alimentari", "fermentazione", "analisi qualitativa", "spettroscopia", "sicurezza in laboratorio"
],
"Biologia e ambiente": [
"divisione cellulare", "mitosi e meiosi", "espressione genica", "trascrizione del DNA", "traduzione dell'RNA",
"mutazioni genetiche", "ereditarietà mendeliana", "epigenetica", "microbioma umano", "omeostasi",
"ormoni e sistema endocrino", "apparato digerente", "apparato respiratorio", "circolazione sanguigna",
"funzionamento dei reni", "muscoli scheletrici", "sinapsi e plasticità cerebrale", "memoria e apprendimento",
"ecosistemi forestali", "catene alimentari", "reti trofiche", "specie invasive", "biodiversità",
"impollinazione", "suolo e fertilità", "eutrofizzazione", "acidificazione degli oceani", "deforestazione",
"servizi ecosistemici", "corridoi ecologici", "riforestazione", "agricoltura rigenerativa", "economia circolare",
"microplastiche", "inquinamento atmosferico", "qualità delle acque", "gestione dei rifiuti", "impronta ecologica",
"adattamento climatico"
],
"Storia e archeologia": [
"civiltà sumera", "antico Egitto", "civiltà minoica", "civiltà micenea", "guerre persiane",
"età di Pericle", "ellenismo", "repubblica romana", "riforme dei Gracchi", "crisi del III secolo",
"Impero bizantino", "Carlo Magno", "feudalesimo europeo", "crociate", "comuni medievali",
"Magna Carta", "peste nera", "caduta di Costantinopoli", "riforma protestante", "Controriforma",
"rivoluzione scientifica", "Illuminismo", "rivoluzione americana", "età napoleonica", "Restaurazione",
"moti del 1848", "imperialismo ottocentesco", "Belle Époque", "rivoluzione russa", "trattati del dopoguerra",
"decolonizzazione africana", "indipendenza dell'India", "costruzione del muro di Berlino", "crisi di Cuba",
"movimenti per i diritti civili", "integrazione europea", "storia della Cina imperiale", "via della seta",
"archeologia preventiva", "fonti orali nella ricerca storica"
],
"Geografia e società": [
"urbanizzazione sostenibile", "città a misura di pedone", "rischio idrogeologico", "desertificazione",
"dinamica delle popolazioni", "transizione demografica", "invecchiamento demografico", "disuguaglianze territoriali",
"globalizzazione delle filiere", "porti e commercio marittimo", "trasporti ferroviari", "mobilità ciclabile",
"turismo responsabile", "sovraffollamento turistico", "aree interne", "spopolamento montano",
"gestione delle risorse idriche", "bacini fluviali", "dighe e loro impatti", "energia nelle città",
"pianificazione territoriale", "confini e frontiere", "geopolitica delle risorse", "sicurezza alimentare",
"migrazioni climatiche", "cambiamento dell'uso del suolo", "cartografia tematica", "sistemi GIS",
"telerilevamento satellitare", "regioni polari", "barriere coralline", "foresta amazzonica",
"Sahel", "Alpi", "delta dei grandi fiumi", "isole e innalzamento del mare",
"distribuzione delle attività industriali", "reti globali di città", "accessibilità ai servizi", "cooperazione internazionale"
],
"Italiano, letteratura e linguistica": [
"analisi del narratore", "focalizzazione narrativa", "tempo del racconto", "spazio simbolico in un romanzo",
"metafora e metonimia", "figure di suono", "enjambement", "endecasillabo", "sonetto",
"canzone petrarchesca", "poesia ermetica", "romanzo storico", "romanzo di formazione", "realismo e naturalismo",
"verismo italiano", "Decadentismo", "Futurismo", "Neorealismo", "letteratura della Resistenza",
"letteratura contemporanea", "commedia dell'arte", "teatro tragico", "teatro dell'assurdo",
"registro linguistico", "variazione dialettale", "prestiti linguistici", "neologismi", "etimologia",
"coerenza e coesione testuale", "argomentazione scritta", "scrittura autobiografica", "recensione critica",
"parafrasi poetica", "commento letterario", "retorica classica", "generi giornalistici",
"titolo e sottotitolo", "linguaggio inclusivo", "semplificazione linguistica", "editing di un manoscritto"
],
"Lingue straniere e traduzione": [
"false friends inglesi", "phrasal verbs", "reported speech", "periodo ipotetico inglese", "passive voice",
"tempi del passato inglese", "collocazioni inglesi", "email formale in inglese", "presentazione in tedesco",
"declinazioni tedesche", "verbi separabili tedeschi", "ordine delle parole tedesco", "passato prossimo francese",
"pronomi relativi francesi", "subjonctif francese", "accordo del participio francese", "ser e estar in spagnolo",
"por e para in spagnolo", "congiuntivo spagnolo", "tempi del passato spagnolo", "敬語 giapponese",
"particelle giapponesi", "ordine della frase giapponese", "toni del cinese mandarino", "classificatori cinesi",
"traduzione audiovisiva", "sottotitolazione", "localizzazione software", "traduzione giuridica",
"traduzione medica", "traduzione di marketing", "adattamento culturale", "transcreation",
"interpretazione consecutiva", "interpretazione simultanea", "glossario terminologico", "memoria di traduzione",
"revisione bilingue", "scrittura interculturale", "pragmatica e cortesia linguistica"
],
"Economia, finanza e impresa": [
"break-even point", "leva operativa", "capitale circolante", "gestione del magazzino", "scorte di sicurezza",
"ciclo monetario", "costo pieno", "activity-based costing", "analisi degli scostamenti", "budget flessibile",
"valutazione di un progetto", "valore attuale netto", "tasso interno di rendimento", "ammortamento",
"punto di pareggio multiprodotto", "segmentazione dei clienti", "customer lifetime value", "costo di acquisizione cliente",
"funnel di vendita", "pricing dinamico", "strategie di fidelizzazione", "posizionamento competitivo",
"analisi SWOT", "analisi PESTEL", "catena del valore", "vantaggio competitivo", "franchising",
"licensing", "crowdfunding", "capitale di rischio", "finanza sostenibile", "obbligazioni",
"fondi indicizzati", "rischio di cambio", "rischio di credito", "assicurazione aziendale",
"controllo di gestione", "governance societaria", "successione d'impresa", "internazionalizzazione"
],
"Informatica e programmazione": [
"ricorsione", "programmazione funzionale", "programmazione a oggetti", "gestione delle eccezioni",
"strutture dati", "liste concatenate", "code e pile", "tabelle hash", "alberi binari", "algoritmi di ordinamento",
"ricerca binaria", "complessità computazionale", "programmazione concorrente", "race condition",
"deadlock", "gestione della memoria", "garbage collection", "pattern MVC", "principi SOLID",
"test unitari", "test di integrazione", "test end-to-end", "continuous integration", "continuous delivery",
"API REST", "GraphQL", "WebSocket", "programmazione asincrona", "gestione delle dipendenze",
"Git e branching", "revisione del codice", "documentazione tecnica", "accessibilità web",
"HTML semantico", "CSS responsive", "JavaScript moderno", "Python per l'analisi dati",
"automazione con script", "ottimizzazione delle query", "monitoraggio applicativo"
],
"Intelligenza artificiale e dati": [
"apprendimento supervisionato", "apprendimento non supervisionato", "apprendimento per rinforzo",
"overfitting e underfitting", "validazione incrociata", "feature engineering", "selezione delle variabili",
"alberi decisionali", "random forest", "gradient boosting", "reti neurali", "backpropagation",
"reti convoluzionali", "modelli transformer", "embedding testuali", "ricerca semantica",
"recupero aumentato da generazione", "valutazione dei modelli linguistici", "allucinazioni dei modelli",
"prompt engineering", "classificazione del testo", "analisi del sentiment", "riconoscimento delle immagini",
"rilevamento delle anomalie", "serie temporali", "previsione della domanda", "sistemi di raccomandazione",
"fairness algoritmica", "spiegabilità dell'AI", "privacy nei dataset", "anonimizzazione",
"data governance", "data storytelling", "qualità dei dati", "bias di campionamento",
"drift dei modelli", "MLOps", "etichette dei dati", "benchmark e metriche", "uso responsabile dell'AI"
],
"Sicurezza informatica e privacy": [
"gestione delle identità", "autorizzazioni basate sui ruoli", "sicurezza degli endpoint",
"segmentazione della rete", "firewall applicativi", "gestione delle vulnerabilità", "patch management",
"principi zero trust", "sicurezza delle API", "protezione da SQL injection", "cross-site scripting",
"cross-site request forgery", "sicurezza delle sessioni", "hashing delle password", "gestione dei segreti",
"crittografia end-to-end", "certificati TLS", "sicurezza del Wi-Fi", "ransomware: prevenzione e risposta",
"social engineering", "formazione anti-phishing", "logging sicuro", "analisi dei log",
"piano di continuità operativa", "disaster recovery", "valutazione del rischio cyber",
"privacy by design", "minimizzazione dei dati", "consenso informato digitale", "cookie e tracciamento",
"gestione dei fornitori IT", "sicurezza del cloud", "sicurezza dei dispositivi mobili",
"politiche BYOD", "audit di sicurezza", "simulazione di incidenti", "responsabilità nella divulgazione",
"protezione dei dati personali", "cancellazione sicura dei dati", "sicurezza della supply chain"
],
"Arte, design e architettura": [
"prospettiva lineare", "chiaroscuro", "composizione fotografica", "teoria del colore", "armonia cromatica",
"tipografia editoriale", "gerarchia visiva", "griglie di impaginazione", "design inclusivo",
"design universale", "progettazione di icone", "identità visiva", "sistemi di marchio", "packaging sostenibile",
"fotografia documentaria", "fotografia di ritratto", "fotografia architettonica", "illuminazione in studio",
"montaggio cinematografico", "linguaggio delle inquadrature", "scenografia teatrale", "costume storico",
"arte concettuale", "Land Art", "Impressionismo", "Cubismo", "Surrealismo", "Bauhaus",
"architettura gotica", "architettura razionalista", "architettura bioclimatica", "riuso degli edifici",
"spazi pubblici", "acustica degli ambienti", "ergonomia degli arredi", "prototipazione rapida",
"design dei servizi", "esperienza utente", "ricerca con utenti", "portfolio creativo"
],
"Musica, cinema e spettacolo": [
"struttura della forma-sonata", "armonia tonale", "intervalli musicali", "accordi di settima",
"contrappunto", "ritmo e metro", "orchestrazione", "strumenti a fiato", "strumenti ad arco",
"musica elettronica", "improvvisazione jazz", "blues", "musica barocca", "romanticismo musicale",
"colonna sonora", "leitmotiv", "sound design", "registrazione multitraccia", "mixaggio audio",
"mastering", "teatro musicale", "regia teatrale", "recitazione realistica", "analisi di una sceneggiatura",
"arco narrativo cinematografico", "montaggio parallelo", "piano sequenza", "documentario osservativo",
"cinema espressionista", "neorealismo cinematografico", "commedia cinematografica", "animazione stop motion",
"effetti sonori", "doppiaggio", "festival cinematografici", "produzione indipendente",
"diritti d'autore musicali", "promozione di un concerto", "organizzazione di una rassegna", "critica cinematografica"
],
"Psicologia e pedagogia": [
"memoria di lavoro", "attenzione selettiva", "condizionamento classico", "condizionamento operante",
"motivazione intrinseca", "motivazione estrinseca", "teoria dell'attaccamento", "sviluppo cognitivo",
"sviluppo socio-emotivo", "intelligenza emotiva", "metacognizione", "apprendimento cooperativo",
"didattica laboratoriale", "valutazione formativa", "rubriche valutative", "Universal Design for Learning",
"gestione della classe", "feedback efficace", "apprendimento basato su progetti", "flipped classroom",
"educazione alla cittadinanza", "alfabetizzazione mediatica", "orientamento scolastico", "dispersione scolastica",
"educazione degli adulti", "apprendimento permanente", "comunicazione non violenta", "ascolto attivo",
"conflitto tra pari", "dinamiche di gruppo", "pregiudizi cognitivi", "stress e coping",
"abitudini e cambiamento comportamentale", "psicologia dello sport", "psicologia del lavoro",
"accessibilità didattica", "didattica plurilingue", "valutazione autentica", "progettazione di una lezione",
"tutoring tra pari"
],
"Salute e benessere": [
"prevenzione cardiovascolare", "pressione arteriosa", "metabolismo energetico", "macronutrienti",
"micronutrienti", "idratazione", "igiene del sonno", "ritmi circadiani", "attività fisica aerobica",
"allenamento di forza", "mobilità articolare", "recupero dopo l'esercizio", "postura al computer",
"ergonomia della postazione", "salute respiratoria", "vaccinazioni e immunità collettiva",
"uso corretto degli antibiotici", "resistenza antimicrobica", "screening e prevenzione",
"lettura delle etichette alimentari", "sicurezza alimentare domestica", "allergie alimentari",
"salute mentale a scuola", "stress lavorativo", "burnout", "primo soccorso: principi generali",
"comunicazione medico-paziente", "alfabetizzazione sanitaria", "valutazione delle fonti mediche",
"salute pubblica", "determinanti sociali della salute", "invecchiamento attivo", "prevenzione degli infortuni",
"benessere digitale", "uso consapevole degli schermi", "salute nei luoghi di lavoro",
"organizzazione dei servizi sanitari", "epidemiologia di base", "sorveglianza sanitaria", "educazione alla salute"
],
"Legge, cittadinanza e istituzioni": [
"gerarchia delle fonti del diritto", "costituzione e principi fondamentali", "separazione dei poteri",
"funzioni del Parlamento", "ruolo del Presidente della Repubblica", "giustizia costituzionale",
"procedimento legislativo", "diritti e doveri dei cittadini", "libertà di espressione",
"diritto alla riservatezza", "contratto e suoi elementi", "responsabilità contrattuale",
"responsabilità extracontrattuale", "tutela del consumatore", "proprietà intellettuale",
"marchi e brevetti", "diritto d'autore", "diritto del lavoro", "contratti di lavoro",
"salute e sicurezza sul lavoro", "mediazione civile", "arbitrato", "processo civile",
"presunzione di innocenza", "principi del processo penale", "giustizia minorile",
"diritto amministrativo", "trasparenza amministrativa", "accesso agli atti", "protezione dei dati",
"diritto ambientale", "reati ambientali", "diritto internazionale", "organizzazioni internazionali",
"diritto dell'Unione europea", "cittadinanza digitale", "disinformazione e libertà di stampa",
"partecipazione civica", "bilancio pubblico", "politiche di welfare"
],
"Comunicazione e marketing": [
"tone of voice aziendale", "storytelling di marca", "marketing dei contenuti", "SEO on-page",
"ricerca delle parole chiave", "architettura dell'informazione", "newsletter efficace", "email marketing",
"campagne social", "calendario editoriale", "community management", "moderazione online",
"gestione delle recensioni", "comunicazione di crisi", "relazioni con i media", "comunicato stampa",
"intervista giornalistica", "fact-checking", "giornalismo dei dati", "infografica informativa",
"copywriting per landing page", "microcopy per interfacce", "call to action", "test A/B",
"ricerca di mercato", "interviste ai clienti", "personas e segmenti", "customer journey",
"brand awareness", "reputazione online", "comunicazione interna", "presentazione commerciale",
"pitch per investitori", "negoziazione commerciale", "comunicazione interculturale",
"scrittura per podcast", "scaletta per webinar", "promozione di eventi", "comunicazione non profit",
"misurazione delle campagne"
],
"Gestione progetti e organizzazione": [
"definizione dell'ambito", "work breakdown structure", "diagramma di Gantt", "percorso critico",
"stima delle attività", "allocazione delle risorse", "gestione delle dipendenze", "registro dei rischi",
"matrice RACI", "gestione degli stakeholder", "riunioni efficaci", "retrospettiva di progetto",
"metodologia Agile", "framework Scrum", "Kanban", "gestione del cambiamento", "piano di comunicazione",
"controllo qualità", "criteri di accettazione", "gestione delle richieste di modifica",
"prioritizzazione MoSCoW", "obiettivi SMART", "OKR", "mappatura dei processi",
"analisi delle cause radice", "miglioramento continuo", "Lean management", "Six Sigma",
"standardizzazione del lavoro", "gestione della conoscenza", "onboarding dei collaboratori",
"delega efficace", "leadership situazionale", "gestione dei conflitti", "lavoro ibrido",
"pianificazione della capacità", "valutazione dei fornitori", "piano di continuità",
"chiusura e lezioni apprese"
],
"Vita pratica e competenze personali": [
"organizzazione di un trasloco", "pianificazione di un viaggio sostenibile", "preparazione di una valigia essenziale",
"confronto tra offerte telefoniche", "lettura di una bolletta energetica", "riduzione dei consumi domestici",
"manutenzione ordinaria della casa", "organizzazione della dispensa", "pianificazione dei pasti",
"spesa alimentare con budget", "conservazione degli alimenti", "coltivazione di erbe aromatiche",
"cura di un orto sul balcone", "compostaggio domestico", "riparazione di piccoli oggetti",
"decluttering responsabile", "gestione delle password personali", "organizzazione dei documenti digitali",
"pianificazione delle scadenze", "metodo di studio distribuito", "tecnica del pomodoro",
"presa di appunti efficace", "preparazione a un colloquio", "negoziazione dello stipendio",
"scrittura di un curriculum", "profilo professionale online", "ricerca di lavoro mirata",
"gestione di una conversazione difficile", "ascolto in una riunione", "parlare in pubblico",
"pianificazione di obiettivi personali", "gestione delle priorità", "decisioni in condizioni d'incertezza",
"valutazione di un acquisto importante", "confronto tra preventivi", "organizzazione di una festa",
"pianificazione di un'attività di volontariato", "sicurezza durante un'escursione", "orientamento con una mappa"
],
"Creatività e scrittura": [
"racconto a punto di vista multiplo", "finale aperto", "inizio in medias res", "dialogo senza descrizioni",
"monologo interiore", "racconto epistolare", "giallo a enigma", "thriller psicologico",
"fantascienza sociale", "fantasy con regole coerenti", "realismo magico", "microfiction",
"racconto in cento parole", "fiaba contemporanea", "favola senza morale esplicita",
"personaggio inaffidabile", "ambientazione distopica", "mondo narrativo originale", "conflitto tra generazioni",
"amicizia improbabile", "viaggio trasformativo", "mistero in un luogo quotidiano", "commedia degli equivoci",
"scena costruita sul sottotesto", "riscrittura da un'altra prospettiva", "poesia a verso libero",
"poesia con vincolo formale", "testo spoken word", "manifesto creativo", "lettera mai spedita",
"diario di un oggetto", "descrizione attraverso i sensi", "incipit alternativo", "sinossi editoriale",
"quarta di copertina", "scheda personaggio", "scaletta narrativa", "dialogo per podcast",
"copione per video breve", "campagna narrativa multicanale"
],
"Etica, filosofia e pensiero critico": [
"etica delle virtù", "utilitarismo", "deontologia", "contrattualismo", "libertà e responsabilità",
"identità personale", "problema mente-corpo", "coscienza", "determinismo e libero arbitrio",
"relativismo morale", "giustizia distributiva", "disobbedienza civile", "etica della cura",
"etica ambientale", "diritti delle generazioni future", "limiti della conoscenza",
"falsificabilità scientifica", "paradigmi scientifici", "induzione e deduzione", "abduzione",
"rasoio di Occam", "paradossi logici", "argomento ad hominem", "falso dilemma",
"pendio scivoloso", "appello all'autorità", "bias di conferma", "bias di disponibilità",
"pensiero probabilistico", "decisioni morali automatizzate", "responsabilità delle piattaforme",
"giustizia algoritmica", "sorveglianza digitale", "privacy e sicurezza", "consumo etico",
"obsolescenza programmata", "valore del lavoro", "significato della felicità", "dialogo socratico"
],
"Educazione civica e sostenibilità": [
"mobilità a basse emissioni", "comunità energetiche", "efficienza degli edifici", "povertà energetica",
"acquisti pubblici sostenibili", "filiera corta", "spreco alimentare", "riuso dei materiali",
"riparabilità dei prodotti", "ecodesign", "impronta idrica", "impronta di carbonio",
"adattamento delle città al caldo", "piani di emergenza locale", "protezione civile",
"volontariato di comunità", "inclusione delle persone con disabilità", "accessibilità dei trasporti",
"pari opportunità", "divario digitale", "alfabetizzazione finanziaria", "contrasto alle frodi online",
"partecipazione dei giovani", "consigli comunali e partecipazione", "beni comuni",
"economia sociale", "commercio equo e solidale", "consumo critico", "turismo accessibile",
"tutela del patrimonio culturale", "valorizzazione dei borghi", "educazione ambientale",
"monitoraggio civico", "open data pubblici", "bilancio partecipativo", "media literacy",
"contrasto alla polarizzazione", "dialogo interculturale", "cooperazione di quartiere", "resilienza comunitaria"
]
}

# Ogni tema genera 40 consegne diverse, con richieste operative variate.
verbs = [
"Spiega", "Analizza", "Confronta", "Illustra", "Approfondisci", "Descrivi",
"Valuta criticamente", "Costruisci un esempio per chiarire", "Prepara una guida pratica per comprendere",
"Individua errori frequenti nell'affrontare", "Sviluppa un caso applicativo su",
"Elabora una mappa concettuale su", "Prepara una lezione introduttiva su",
"Scrivi una sintesi strutturata di", "Progetta un'attività didattica dedicata a",
"Formula cinque domande di verifica su", "Crea un esercizio graduato su",
"Risolvi un caso concreto relativo a", "Definisci i concetti fondamentali di",
"Esamina vantaggi, limiti e criticità di", "Presenta un esempio quotidiano di",
"Ricostruisci le fasi principali di", "Chiarisci le differenze tra approcci a",
"Prepara una checklist per valutare", "Imposta un piccolo progetto su",
"Indica quali dati servono per studiare", "Costruisci una tabella comparativa su",
"Scrivi un dialogo didattico che introduca", "Spiega a un principiante come affrontare",
"Proponi un esperimento o una simulazione su", "Individua le ipotesi implicite in",
"Valuta l'affidabilità di un'affermazione riguardante", "Crea un glossario essenziale per",
"Riassumi i principali dibattiti intorno a", "Proponi tre scenari realistici legati a",
"Prepara una presentazione breve su", "Trasforma le informazioni su in una procedura",
"Indica indicatori utili per misurare", "Costruisci una rubrica per valutare",
"Collega il tema di a un problema contemporaneo"
]
formats = [
"con definizioni, esempi e una breve conclusione.",
"indicando passaggi, motivazioni e possibili limiti.",
"per un pubblico senza conoscenze preliminari.",
"con un livello di approfondimento universitario e fonti da verificare.",
"usando un caso realistico e dati dichiarati come ipotetici.",
"distinguendo fatti accertati, interpretazioni e questioni aperte.",
"in forma schematica, con una tabella riassuntiva finale.",
"mettendo in evidenza cause, conseguenze e collegamenti.",
"con almeno due esempi e un controesempio.",
"proponendo un'attività pratica e criteri per verificarne l'esito."
]

prompts = []
for cat, topics in categories.items():
    for i, topic in enumerate(topics):
        verb = verbs[i % len(verbs)]
        fmt = formats[(i // len(verbs)) % len(formats)]
        prompts.append(f"{verb} {topic}, {fmt}")

# We need exactly 800, selecting 40 topics per category.
assert len(categories) == 20
assert all(len(v) == 40 for v in categories.values())
assert len(prompts) == 800

lines = ["800 PROMPT AGGIUNTIVI", "Raccolta di consegne originali in italiano, organizzate per area tematica.", ""]
idx = 1
for cat, topics in categories.items():
    lines.append(cat.upper())
    for topic in topics:
        verb = verbs[(idx - 1) % len(verbs)]
        fmt = formats[((idx - 1) // len(verbs)) % len(formats)]
        lines.append(f"{idx:03d}. {verb} {topic}, {fmt}")
        idx += 1
    lines.append("")

content = "\n".join(lines)
output_path = "800_prompt_aggiuntivi.txt"
pypandoc.convert_text(content, "plain", format="md", outputfile=output_path, extra_args=["--standalone"])
print(f"Creato: {output_path} — {idx-1} prompt in 20 categorie.")

