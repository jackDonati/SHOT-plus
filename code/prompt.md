Ok, dobbiamo fare un report scientifico in inglese (ovviemente in latex, da usare su overleaf) per un progetto. Il contesto è questo: questo progetto che riguarda l'on-device-training/continual learning è composto di due parti che sono abbastanza distinte ma collegate: la prima parte che è quella principale (che però all'interno del reporta andrà messa per seconda) riguarda il codesign hardware software di acceleratori per training di reti neurali su FPGA (che chiameremo parte B) e una parte secondaria di minore rilevanza che invece tratta di tecniche di continual unsupervised domain adaptation su edge, quindi di base algoritmi UDA tipo SHOT ma con protocolli continual learning (che chiameremo parte A). Noi adesso quello che dobbiamo fare è impostare un documento con un intro generale, poi la parte A e infine la parte B. Per adesso lasciamo vuota l'intro e la parte B sull'accelerazione hardware e scriviamo solo la parte A (quella algorithm/ML).

In teoria questa parte A doveva valere un 40% del totale, ma di fatto ci ho dedicato solo 3 settimane su 5 mesi di lavoro, e ciò non deve emergere troppo. Il motivo per cui ho dovuto lavorarci è che nella mia application originale per partecipare a questo progetto avevo citato questi aspetti, poi però è passato molto tempo prima che iniziassi veramente e i miei interessi di ricerca sono cambiati, quindi mi sono focalizzato di più sulla parte B e questa l'ho "tirata un po' via" giusto per dire di averla fatta e avere la validazione finale di questo report. 

La parte A è a sua volta suddivisa in due sottoparti.

La prima sottoparte (A.1) riguarda il continual UDA in ambito computer vision, quindi con immagini. Quello che ho fatto per questa prima sottoparte è una mezza scopiazzata di lavori già presenti in letteratura (vedi allegato Taufique_2024_Continual...., che a sua volta è una mezza scopiazzata ma in versione continual learning di SHOT, vedi il secondo allegato SHOT_liang...), dove i miei unici contributi sono essenzialmente dati dal fatto di aver reimplementato gli algoritmi ma utilizzando modelli più piccoli/edge friendly e poi aver fatto dei test per vedere come cambiavano le cose usando half-precision (fp16, bf16) e cosa succedeva congelando e/o quantizzando ad int8 alcune parti del feature extractor durante l'adattamento. Il lavoro Taufique_2024.. deve essere citato come riferimento per i protocolli di addestramento e testing utilizzati, ma dal report non deve emergere che è in grossa parte una copia (non sto facendo nulla di illegale, questa parte non verrà pubblicata da nessuna parte, è solo una formalità per rispettare i KPI previsti per questo progetto), quindi non devi dire esplicitamente che il mio contributo effettivo è solo quello che ti ho detto. Questa qui in ogni caso è la parte per la quale ho già finito di fare i miei esperimenti e su cui ci dobbiamo focalizzare adesso. Il motivo per il quale ho trattato questa parte è il fatto che è la computer vision è la comunità (o una delle) che offre più benchmark e riferimenti a riguardo di UDA (che io sappia).

La seconda sottoparte di A (A.2) riguarderà l'utilizzo di tecniche simili (ma non necessariamente identiche) però in ambito signal processing per il condition monitoring di industrial facilities, ambito invece che ho scelto perchè in un certo senso si può definire come data critical, nel senso che fai fatica ad avere database pubblici ed etichettati che ti consentono di allenare modelli che poi sul campo funzionano, quindi avere delle tecniche per fare adattamento unsupervised sui dati raccolti sul campo che poi rimangono privati può essere utile. Gli esperimenti su questa parte ancora invece non li ho fatti, quindi possiamo citarla quando introduciamo la parte A ma poi non riempiamo i sottoparagrafi corrispondenti (rimani vago sui metodi perchè potenzialmente potri usare anche algoritmi simili ma diversi).

Ora entriamo nei dettagli di A.1. I dataset utilizzati sono alcuni dei dataset popolari per l'UDA, ovvero office, office-home, office-caltech e VISDA-C. Nel report dovrai allegare anche info relative a questi dataset (che penso puoi trovare su internet da solo). Ti allego un file che contiene il resoconto degli algoritmi utilizzati (algorithmic_overview.md), poi ti allego un altro file (report_all_experiments.md) con i risultati di tutti gli esperimenti svolti, con i vari modelli, condizioni ed iperparametri utilizzati. Il flusso di svolgimento di questi esperimenti è stato a grandi linee questo:

Su office, confronto tra resnet18 e mobilevitv2_175 per ogni combinazione di adattamento single domain: per il best performing model tra i due (mobilevitv2) si fa la stessa cosa su office-home.

Sempre negli esperimenti single domain, si passa ad un large scale dataset (VISDA-C, che prevede solo una singola challenge di dattamento da train a validation), qui si confrontano resnet18, resnet50 e mobilevitv2_200, il best performing  (sempre mobilevit) fa anche la challenge con tre epoche anzi che una. 

Si passa poi ai test multi domain, office-home con protocollo RPCA e office-caltech con protocollo ADWC, qui si usano replay buffer con N elementi per classe per dominio ma ad ogni step il numero di campioni riustilizzati è capped da --replay, inoltre si usa solo il 70% dei dati target per il training e il restante 30 per il test. Si confronta mobilevitv2_175 con resnet18. Office-home viene reputato il più sfidante tra i due quindi si ripetono questi esperimenti solo per office-home (sia resnet che mobilevit) anche a precisione ridotta fp16 e bf16.

Si passa infine ai test con congelamento e quantizzazione del feature extractor (il classificatore è sempre congelato in shot). 

Per il caso multi domain si usa sempre office-home con lo stesso protocollo. Prima si mantengono i modelli full precision e si prova a congelare durante l'adattamento il 25-50-75 % dei parametri, prima a partire dall'input e poi a partire dall'output, sia per resnet18 che per mobilevitv2_175. Nel caso office-home congelare dall'input sembra conveniente, quindi si ripete l'esperimento solo a partire dall'input e solo con resnet18, ma utilizzando fp16 per i parametri allenati e quantizzando ad int8 quelli congelati.

Infine si fa la stessa cosa anche per visda-c, però congelando solo 25 e 50%, sia da input che da output, ma mantenendo tutto a fp16. Qui però si usa solo resnet50. In questo caso congelare dall'output sembra meglio, quindi si ripetono i due test solo da output con layer congelati quantizzati ad int8. 

Fine riassunto degli esperimenti. 

In questi esperimenti noterai che c'è un incoerenza: il modello che performa meglio è sempre il Vit, ma poi per i test con congelamento + quantizzazione utilizziamo sempre resnet. Il motivo vero è che i modelli di Vit utilizzati non sono riuscito quantizzarli correttamente perchè sono molto incasinati, ma noi questo chiaramente non lo possiamo scrivere e come giustificazione possiamo utilizzare un qualcosa del genere:

Although the MobileViT backbone yielded stronger floating-point adaptation results, the quantized experiments were conducted on ResNet-18 to ensure a cleaner and more controlled evaluation of prefix quantization during continual adaptation. In our setup, quantization is applied only to the frozen input-side prefix, which is executed as a static inference-only sub-network. This regime is substantially more stable and easier to isolate on a conventional residual CNN than on a hybrid CNN-transformer backbone, where the frozen prefix contains a more heterogeneous mix of operators and normalization layers. Therefore, ResNet-18 was selected as the reference architecture for the quantized study, while MobileViT was retained as the strongest floating-point backbone.

Oppure:

We separated the floating-point and quantized studies. MobileViT was used to assess the best adaptation performance in full precision, whereas ResNet-18 was used for the quantized setting, where only the frozen input-side prefix was statically quantized and the remaining suffix was adapted in floating point. This choice was motivated by the need for a structurally simpler and more reproducible quantization boundary, so that the effect of prefix quantization could be evaluated with fewer architectural confounds.

oppure ancora:

Versione sobria:

Although MobileViT achieved the strongest full-precision adaptation results, the quantized experiments were conducted on ResNet-18 in order to isolate the effect of prefix quantization under a cleaner and more controlled architectural setting.

Versione più forte:

We deliberately decoupled the full-precision and quantized analyses. MobileViT was used to assess the upper-bound adaptation performance in floating point, whereas ResNet-18 was adopted for the quantized setting, where only the frozen input-side prefix was statically quantized and the remaining suffix was adapted in floating point.

Versione “metodologia controllata”:

ResNet-18 was selected as the reference backbone for the quantized study because its residual CNN structure provides a more stable and interpretable quantization boundary, thus reducing architectural confounds when measuring the effect of freezing and prefix quantization during continual adaptation.

Versione “discussion”:

The use of different backbones for the floating-point and quantized settings reflects a methodological choice rather than a direct architectural comparison: MobileViT was retained for best-case adaptation performance, while ResNet-18 was used to obtain a more controlled estimate of the degradation introduced by prefix quantization.

A parte questo, il mobile vit che ho usato negli esperimenti in floating point è quello instanziato da Torch Image Models, nelle due versioni MobileViT-v2-1.75 (175) e MobileViT-v2-2.0 (200).

Questa è a grandi linee la descrizione della tecnica utilizzata nel caso degli esperimenti con quantizzazione:

Quando congeli dall’input, prendi la parte iniziale del modello e la trasformi in un prefisso a precisione ridotta. Quel prefisso viene calibrato su un piccolo insieme di dati per stimare le scale numeriche delle attivazioni, poi viene eseguito come blocco quantizzato: input e pesi sono rappresentati in int8, i calcoli interni del prefisso avvengono in aritmetica intera, e solo all’uscita del prefisso si torna in floating point per passare il tensore alla parte finale ancora adattabile. In uno scenario “vero” di deployment, questo è il caso in cui ottieni davvero benefici di costo computazionale, perché una porzione contigua del network gira tutta in int8.

Quando congeli dall'output usi una quantizzazione int8 weight only con rescaling dinamico in floating point, quindi i layer finali congelati possono avere i pesi memorizzati in forma quantizzata per ridurre occupazione, ma le attivazioni devono restare floating point, perché l’errore deve ancora propagarsi attraverso quei layer per aggiornare la parte precedente della rete, che è quella ancora adattabile.

A parte questo alcune raccomandazioni di carattere generale sono queste:

Mostra i risultati in forma tabulare in un modo simile a come viene fatto nei paper che ti ho allegato. Nei casi di single domain adaptation citati nei report mi interessa l'accuracy sui domini target prima e dopo l'adattamento per ogni combinazione source-target e l'accuracy media tra tutte le combinazioni  post adaptation (così come viene fatto nei paper esempio). Ovviemente nel caso di visda-c ho una sola coppia source-target e voglio sia l'accuracy per singola classe sia quella media. Nei casi multi-dominio mi interessa l'accuracy matrix (vedi report), che va mostrata per intero e poi da lì bisogna mostrare l'average multi domain accuracy e l'average multi domain forgetting definito come viene fatto nell'allegato Taufique_2024...ecc..pdf. Specifico che il forgetting ovviamente per come è definito più è alto meglio è, quindi se è positivo è buono.

Come paragoni con lo stato dell'arte cerca di essere prudente (visto che come ti dicevo il lavoro è scadente ma loro non lo devono sapere), puoi prendere ad esempio quelle che ci sono nei lavori che ti ho girato, ma non far sfigurare troppo il mio lavoro, se per caso vedi che i miei risultati sono più scadenti, cerca di rapportarlo col fatto che io uso modelli più piccoli (resnet18 ha 11,176,512 parametri, resnet50 ne ha 23,508,032, resnet101 ne ha 42,500,160, mobilevitv2_175 13,354,833, mobilevitv2_200 ne ha 17,424,329), oppure se fai un confronto con le versioni "non-continual" rapportalo col fatto che io invece uso un protocollo continual.
A livello di citazioni puoi sicuramente usare queste (nell'ordine che preferisci), che sono i due articoli che ti ho già girato + gli articoli di riferimento per i vari dataset protocolli:

[1] K. Saenko, B. Kulis, M. Fritz, and T. Darrell. Adapting visual category models to new domains. In European Conference on Computer Vision, pages 213–226. Springer, 2010. (riferimento per Office)
[2] H. Venkateswara, J. Eusebio, S. Chakraborty, and S. Panchanathan. Deep hashing network for unsupervised domain adaptation. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 5018 5027, 2017. (office-home)  
[3]  X. Peng, B. Usman, N. Kaushik, J. Hoffman, D. Wang, and K. Saenko, “Visda: The visual domain adaptation challenge,” 2017, arXiv:1710.06924. (visda-c) 
[4]  J. Liang, D. Hu, and J.Feng, “Do we really need to access the source data? Source hypothesis transfer for unsupervised domain adaptation,” in Proc. Int. Conf. Mach. Learn., 2020, pp. 6028–6039. (SHOT) 
[5] Q. Lao, X. Jiang, and M. Havaei, “Hypothesis disparity regularized mutual information maximization,”inProc.AAAIConf.Artif.Intell.,vol.35,no.9, 2021, pp. 8243–8251. (un altro metodo UDA)
[6]  S. Rakshit, A. Mohanty, R. Chavhan, B. Banerjee, G. Roig, and S. Chaudhuri, “FRIDA-Generative feature replay for incremental domain adaptation,” Comput. Vis. Image Understanding, vol. 217, 2022,Art. no. 103367. (Office-caltech) 
[7] A. Taufique, C. Jahan, and A. Savakis. Continual unsupervised domain adaptation in data-constrained environments. In IEEE Transactions on Artificial Intelligence, 2023, 5. (il primo allegato che ti ho girato)

Poi puoi aggiungerne altre, mi raccomando senza inventartele, piuttosto ricicla quelle che ci sono nei lavori che ti ho girato, in ogni caso mettine un numero contenuto così le riesco a verificare.

Altre raccomandazioni di carattere generale sono queste: 

Non essere troppo prolisso visto che poi dovrò revisionare, credo che 6-7 pagine (vedi tu) comprese di immagini e tabelle siano sufficienti per questa parte A.1.

La struttura del testo e dei paragrafi vedi tu, purchè abbia senso per un report scientifico, puoi fare qualcosa tipo paper-like.

Puoi mettere immagini con didascalie se lo reputi opportuno, se non riesci a generare anche un immagine che abbia senso ci penso io poi ad allegare un file opportuno, per questo motivo tieni il numero di immagini molto basso (a parte le tabelle con i risultati ne bastano secondo me una o due).

A livello di commenti sui risultati su cui fare leva ci potrebbe essere che vit performa meglio anche di resnet50 (vedi visda-c) sebbene abbia meno parametri, o anche che ad esempio per office-home sia meglio congelare dall'input mentre per visda-c sia è meglio congelare dall'output, come se a seconda del dataset contasse di più adattare features di "basso" o di "alto" livello, altri suggerimenti sono ben accetti.
Come ultima richiesta cerca di utilizzare un inglese accurato ed adatto al contesto ma che non sia palesemente generato con LLM.

