|     |     | DEPARTMENT | OF DATA | SCIENCE | AND |
| --- | --- | ---------- | ------- | ------- | --- |
ARTIFICIALINTELLIGENCE
INDIANINSTITUTEOFTECHNOLOGYMADRAS
CHENNAI–600036
| AI-Driven | Talent   | Matching     | for Internal |     |     |
| --------- | -------- | ------------ | ------------ | --- | --- |
| Project   | Staffing | at Cognizant |              |     |     |
AProjectReport
Submittedby
SATHWIKPENTELA
Fortheawardofthedegree
Of
MASTEROFTECHNOLOGY
May2026

|     |     | DEPARTMENT | OF DATA | SCIENCE | AND |
| --- | --- | ---------- | ------- | ------- | --- |
ARTIFICIALINTELLIGENCE
INDIANINSTITUTEOFTECHNOLOGYMADRAS
CHENNAI–600036
| AI-Driven | Talent   | Matching     | for Internal |     |     |
| --------- | -------- | ------------ | ------------ | --- | --- |
| Project   | Staffing | at Cognizant |              |     |     |
AProjectReport
Submittedby
SATHWIKPENTELA
Fortheawardofthedegree
Of
MASTEROFTECHNOLOGY
May2026
©2026IndianInstituteofTechnologyMadras

|                      | THESIS           | CERTIFICATE |            |           |          |
| -------------------- | ---------------- | ----------- | ---------- | --------- | -------- |
| This is to undertake | that the Project | Report      | titled     |           |          |
|                      |                  |             | AI-DRIVEN  | TALENT    | MATCHING |
|                      |                  |             | COGNIZANT, | submitted | by me to |
| FOR INTERNAL         | PROJECT          | STAFFING    | AT         |           |          |
theIndianInstituteofTechnologyMadras,fortheawardofMasterofTechnology,isa
bonafiderecordoftheresearchworkdonebymeunderthesupervisionofProf.Nandan
Sudarsanam. The contents of this Project Report, in full or in parts, have not been
submittedtoanyotherInstituteorUniversityfortheawardofanydegreeordiploma.
| Chennai600036 |     |     |     | SathwikPentela |     |
| ------------- | --- | --- | --- | -------------- | --- |
Date: 01May2026
Dr. NandanSudarsanam
Researchadvisor
Professor
DepartmentofDataScienceandAI
IITMadras
©2026IndianInstituteofTechnologyMadras

ACKNOWLEDGEMENTS
I would like to express my sincere gratitude to Prof. Nandan Sudarsanam, my thesis
supervisor, for his guidance, critical feedback, and consistent support throughout the
course of this project. His rigour in framing problems precisely and his insistence on
grounding design choices in evidence shaped this work substantially. I am grateful to
theData ScienceandArtificial Intelligence teamatCognizant Technology Solutionsfor
providing access to the historical staffing data that made this project possible, and for
theirengagementwiththeproblemcontextduringtheearlystagesofthiswork. Iwould
also like to thank Aakash Sharraf, Project Associate at Wadhwani School of AI, IIT
Madras,forhissupportandinputsduringthecourseofthisproject. Finally,Ithankthe
Department ofData Science and Artificial Intelligence at IIT Madrasfor theresources
andacademicenvironmentthatsupportedthisresearch.
i

ABSTRACT
KEYWORDS serviceorderranking;jobarchetypeclustering;demandweighting;
skill substitutability graph; profile correction; talent matching;
workforceintelligence;internalstaffingautomation
Cognizant’sincumbentstaffingsystemscorescandidatesagainstServiceOrdersusing
keywordoverlap,andevaluationonhistoricalhiringdatarevealsafundamentalfailure:
it assignshigher scores to rejectedcandidates than to hiredones, achievingan AUCof
0.335onheld-outdata. Hiringmanagersoverrideitinapproximately85%ofdecisions.
ThisprojectbuildsaTalentIntelligenceEnginethatreplaceskeywordmatchingwitha
data-drivenpipelinetrainedon35,163ServiceOrdersand140,380candidateproposals.
Threemodulesaddresstherootcausesofthisfailure. TheDemandIntelligencemodule
clustersServiceOrdersinto220jobarchetypesandderivesper-clusterskillimportance
weights from a global Random Forest trained on the historical selection funnel, using
permutationimportancerestrictedtoeachcluster’svocabulary. ASkillGraphencodes
substitutabilityand prerequisite relationshipsacross 10,128 canonical skills, constructed
via dense embeddings and large-scale LLM edge judgment. The Supply Intelligence
modulederivesahireabilitypriorandanoperationalcompatibilitymodelfromhistorical
proposaldata,andappliesathree-tierprojecthistorycorrectiontodetectinflatedorstale
proficiency claims. The Matching Engine combines these into a single interpretable
normalised scorefunctionand exposes five operationalquery modescovering candidate
ranking, opportunity matching, skill gap analysis, demand forecasting, and lookalike
search.
Onskill-drivenhiringdecisions,Precision@3improvesfrom47.4%to82.1%overthe
incumbent,andAUCimprovesfrom0.335to0.604. Ablationresultsconfirmthatthe
skillgraphcontributesthelargestindividualgain. Thesystemisvalidatedonheld-out
historicaldataanddesignedfordeployment.
iii

CONTENTS
Page
| ACKNOWLEDGEMENTS |              | i   |
| ---------------- | ------------ | --- |
| ABSTRACT         |              | iii |
| CHAPTER1         | INTRODUCTION | 1   |
1.1 Background . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 1
1.2 Motivation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 2
1.3 ScopeoftheProject . . . . . . . . . . . . . . . . . . . . . . . . . . . 2
1.4 ScopeofThisReport . . . . . . . . . . . . . . . . . . . . . . . . . . . 3
1.5 OrganisationoftheReport . . . . . . . . . . . . . . . . . . . . . . . . 3
| CHAPTER2 | PROBLEMSTATEMENTANDMOTIVATION | 5   |
| -------- | ----------------------------- | --- |
2.1 Introduction . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5
2.2 ChallengesinLarge-ScaleResourceAllocation . . . . . . . . . . . . . 5
2.3 TheIncumbentSystemandItsFailure . . . . . . . . . . . . . . . . . . 7
2.4 FormalProblemDefinition . . . . . . . . . . . . . . . . . . . . . . . . 8
2.5 TheTwo-LevelView: LocalMatchingandGlobalAllocation . . . . . 8
2.6 ScopeandLimitations . . . . . . . . . . . . . . . . . . . . . . . . . . 9
| CHAPTER3 | LITERATUREREVIEW | 11  |
| -------- | ---------------- | --- |
3.1 TalentMatching: AcademicFoundations . . . . . . . . . . . . . . . . 11
3.2 InternalTalentMarketplacesandEnterpriseSystems . . . . . . . . . . 12
3.3 SkillOntologiesandSkillGraphs . . . . . . . . . . . . . . . . . . . . 12
3.4 OptimisationandWorkforceAllocation . . . . . . . . . . . . . . . . . 13
3.5 SummaryandResearchGaps . . . . . . . . . . . . . . . . . . . . . . 13
| CHAPTER4 | SYSTEMARCHITECTURE | 15  |
| -------- | ------------------ | --- |
4.1 Overview . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 15
4.2 SharedDataFoundation . . . . . . . . . . . . . . . . . . . . . . . . . 16
4.3 BuildOrderandModuleDependencies . . . . . . . . . . . . . . . . . 17
4.4 Cross-ModuleDesignConventions . . . . . . . . . . . . . . . . . . . 17
4.5 SystemInputsandOutputs . . . . . . . . . . . . . . . . . . . . . . . . 18
| CHAPTER5 | DEMANDINTELLIGENCE | 19  |
| -------- | ------------------ | --- |
5.1 PurposeandDesignRationale . . . . . . . . . . . . . . . . . . . . . . 19
5.2 Module1A:DemandWeighting . . . . . . . . . . . . . . . . . . . . . 19
5.3 Module1B:SkillGraph . . . . . . . . . . . . . . . . . . . . . . . . . 23
5.4 EvaluationandResults . . . . . . . . . . . . . . . . . . . . . . . . . . 25
v

CHAPTER6 SUPPLYINTELLIGENCE 29
6.1 PurposeandDesignRationale . . . . . . . . . . . . . . . . . . . . . . 29
6.2 SkillCanonicalisation . . . . . . . . . . . . . . . . . . . . . . . . . . 29
6.3 EmployeeVectorisation . . . . . . . . . . . . . . . . . . . . . . . . . 30
6.4 HireabilityPriorandOperationalCompatibility . . . . . . . . . . . . . 30
6.5 EffectiveProficiencyComputation . . . . . . . . . . . . . . . . . . . . 31
6.6 Validation . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 32
CHAPTER7 MATCHINGENGINEANDOPERATIONALUSECASES 35
7.1 PurposeandDesignPhilosophy . . . . . . . . . . . . . . . . . . . . . 35
7.2 TheCoreScoreFunction . . . . . . . . . . . . . . . . . . . . . . . . . 35
7.3 UseCase1: ServiceOrdertoCandidateRanking . . . . . . . . . . . . 36
7.4 UseCase2: EmployeetoOpenRoleRecommendation . . . . . . . . . 37
7.5 UseCase3: UpskillingRecommendations . . . . . . . . . . . . . . . 37
7.6 UseCase4: OrganisationalDemandForecasting . . . . . . . . . . . . 38
7.7 UseCase5: LookalikeSearch . . . . . . . . . . . . . . . . . . . . . . 39
7.8 AblationResults . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 39
7.9 EngineeringConsiderations . . . . . . . . . . . . . . . . . . . . . . . 40
7.10 PrototypeDemonstration . . . . . . . . . . . . . . . . . . . . . . . . . 40
CHAPTER8 DISCUSSIONANDFUTUREWORK 45
8.1 SummaryofContributions . . . . . . . . . . . . . . . . . . . . . . . . 45
8.2 Limitations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 46
8.3 FutureWork . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 47
BIBLIOGRAPHY 49

CHAPTER 1
INTRODUCTION
1.1 BACKGROUND
LargeITservicesandconsultingorganisationsoperateincomplexenvironmentswhere
multiple projects run in parallel, teams are distributed across regions, and workforce
skills evolve rapidly. Ensuring that the right employees work on the right projects at the
righttimeisessentialformaintainingdeliveryquality,controllingcosts,andsupporting
employeecareergrowth.
Cognizant Technology Solutions, one of the world’s largest IT services companies,
managesthischallengethroughaplatformcalledtheTalentManagementPortal(TMP).
When a new project requirement arises, it is expressed as a Service Order (SO), a
structureddocument listing required skills, proficiencylevels, role specifications, and
organisational metadata. The TMP scores available candidates against the SO using
keyword-basedmatchingandreturnsarankedlistforthehiringmanager’sreview.
In recent years, enterprises across the industry have begun recognising the limits of
keyword-based staffing systems and have invested in internal talent marketplaces that
use richer AI-driven approaches to connect employees with opportunities. Platforms
such as Eightfold AI and Gloat represent the commercial frontier of this shift. This
project is motivated by the specific need to understand why the incumbent system at
Cognizantfails,andtodesignandbuildaprincipledreplacementgroundedindatafrom
theorganisation’sownhistoricalhiringbehaviour.

1.2 MOTIVATION
A keyword-based staffing system rests on three assumptions: that the skills listed in a
ServiceOrderaretherightonestoevaluatecandidateson,thatalllistedskillsareequally
important,andthatstatedproficiencyisareliablesignalofactualcapability. Allthree
breakdowninpractice.
ServiceOrders are writtenby projectmanagerswhose listings reflect habitrather than
whatempirically distinguisheshiredcandidates fromrejectedones. Employeeprofiles
are self-reported and rarely updated. When these two imperfect representations are
matchedbykeywordoverlapwithequalskillweights,theresultsarenotmerelynoisy
but systematically wrong: the TMP scores rejected candidates a mean of 74.5 versus
55.4forhiredcandidates,withanAUCof0.335onheld-outdata,andhiringmanagers
override it in approximately 85% of cases. Fixing this requires learning which skills
actually matter for each role type, understanding how skills relate to one another, and
correctingfornoiseinself-reportedprofiles.
1.3 SCOPEOFTHEPROJECT
ThisprojectdesignsandbuildsaTalentIntelligenceEngineforinternalprojectstaffingat
Cognizant,operatingontheorganisation’shistoricalhiringdata. Theengineaddressesthe
structuralfailuresoftheincumbentkeyword-basedsystembylearningwhichskillspredict
hiring outcomes from past decisions, encoding skill relationships and substitutability,
and correcting for noise in self-reported employee profiles. The result is a modular,
interpretable pipeline that supports candidate ranking, employee opportunity matching,
skillgapanalysis,organisationaldemandforecasting,andworkforceplanningqueries.
ThesystemarchitectureandmoduledesignaredescribedindetailbeginninginChapter4.
2

1.4 SCOPEOFTHISREPORT
Thisreportpresentsthecompletedesign,methodology,andempiricalevaluationofthe
TalentIntelligenceEngine. Eachmodulechapterintegratesmethodologyandresultsrather
thanseparating them. TheDemandIntelligencemodulehas beenrigorously evaluated
against held-out historical data and compared against the TMP baseline. The Supply
Intelligence module contributes trained artifacts (hireability prior and compatibility
model) validated throughablation, anda profile correctionmechanism demonstrated on
synthetic scenarios. The Matching Engine integrates all upstream components into a
validated scorefunction with five operational query modes. A prototype demonstration
ofallfiveusecasesisdescribedinChapter7.
1.5 ORGANISATIONOFTHEREPORT
• Chapter 2 presents the problem statement in full, including the challenges of
large-scaleresourceallocation,theempiricalcaseagainsttheincumbentsystem,
andaformaldefinitionofthefiveoperationalproblemstheengineaddresses.
• Chapter3 reviewsrelevantacademicand industryworkacrossjob recommender
systems,internaltalentmarketplaces,skillontologies,andworkforceoptimisation.
• Chapter4describestheoverallsystemarchitecture: thethree-modulepipeline,
shareddatafoundations,andthedesignprinciplesthatconnectthemodules.
• Chapter 5 covers the Demand Intelligence module in full, including SO
vectorisation, archetype clustering, the global Random Forest and per-cluster
importanceweights,theSkillGraph,andevaluationresultsagainstTMP.
• Chapter6coverstheSupplyIntelligencemodule: skillcanonicalisation,employee
vectorisation, hireability prior, compatibility model, and project history profile
correction.
• Chapter7describestheMatchingEngine,allfiveoperationalusecases,ablation
results,andtheprototypedemonstration.
• Chapter8discussescontributions,limitations,andfuturedirections.
3

CHAPTER 2
PROBLEM STATEMENT AND MOTIVATION
2.1 INTRODUCTION
TalentallocationisoneofthemostoperationallyconsequentialprocessesinalargeIT
servicesorganisation. Cognizant managesa workforce distributedacross thousandsof
projects, multiplebusiness units, and geographiesworldwide. Each project demandsa
specificcombinationoftechnicalskills,experiencelevels,anddomainknowledge,and
theserequirementsshiftcontinuouslyasclientneedsevolve,technologieschange,and
projectphasesprogress.
The mechanism through which Cognizant connects available employees to project
requirements is the Service Order. When a project team needs to hire for a role, they
createanSOspecifyingtherequiredskills,theproficiencyleveldemandedforeachskill,
theorganisationalcontext(grade,vertical,businessunit),andthetimeline. Candidates,
eitherfromthebenchorsourcedexternally,areproposedagainsttheSO,andahiring
managerdecideswhotoselect.
Atscale,withtensofthousandsofSOsandhundredsofthousandsofcandidateproposals
eachyear,manualevaluationofeverycandidateforeveryroleisnotfeasible. Automation
isnotoptional;itisstructural. Thequestioniswhethertheautomationinplaceishelping
orharmingtheprocess.
2.2 CHALLENGESINLARGE-SCALERESOURCEALLOCATION
Severalstructuralfactorsmakethestaffingproblematenterprisescalegenuinelydifficult,
independentofanyspecificsystem’sdesign.
Semantic gap between demand and supply representations. Service Orders and

employeeprofiles are createdby different peopleusing different conventions. A project
manager writing an SO may list “React.js” while a candidate’s profile says “ReactJS”
or “React 18.” More substantively, a manager may list Java as a required skill when
the actual work requires Spring Boot, or list Python when the project is primarily a
scikit-learnmodellingtask. Thesemanticgapbetweenwhatiswrittenandwhatismeant
islargeandinconsistent.
Skill substitutability andadjacency. Manytechnical skills are partially substitutable.
AstrongAngulardevelopercantypicallybeproductiveonaReactprojectafterashort
transition. Acandidatewithdeep PySparkexperienceislikelycapable inDatabricks. A
keyword-matchingsystemthattreatstheseasentirelydistinctskillssystematicallyrejects
qualifiedcandidatesandsurfacesunqualifiedoneswhensurfacetermshappentomatch.
Profileinflationand staleness. Employeeskillprofiles areself-reported. Thereislittle
incentivetomarkproficiencyhonestlywhenahigherstatedlevelimprovesthechanceof
beingproposedagainstattractiveSOs. Profilesarealsorarelyupdated,andskillslisted
as current mayreflect work done several years ago. The result isthat stated proficiency
isanoisy,ofteninflatedsignalofactualcapability.
Demandnoise. NotallskillslistedinanSOareequallyimportant. Aprojectmanager
maylisttenskills, ofwhichthreearegenuinelydiscriminatingforhiringandsevenare
backgroundcontextorhabitualinclusions. Asystemthatweightsalllistedskillsequally
missesthesignalthatdistinguisheshiresfromrejections.
Logisticalrejectionnoise. Asubstantialfractionofcandidaterejectionsinhistorical
data are not skill-based. Positions fill when the first suitable candidate is selected,
and subsequent proposals are rejected not because of skill mismatch but because the
role is already filled. Candidates also withdraw, timelines change, and SOs close for
administrativereasons. Anysystemtrainedorevaluatedonthisdatawithoutaccounting
forlogisticalrejectionswilllearnthewrongsignal.
6

2.3 THEINCUMBENTSYSTEMANDITSFAILURE
Cognizant’s existing staffing automation is the Talent Management Portal (TMP). It
scorescandidatesagainstServiceOrdersusingkeyword-basedmatching: acandidate’s
statedskillsarecomparedagainsttheSO’srequiredskills,andtheoverlapdetermines
thescore.
EvaluationoftheTMPonaheld-outsetofhistoricalhiringdecisionsproducestheresults
shown in Table 2.1. The findings arenot merely that the system is imprecise; they show
thatitissystematicallywronginaspecificdirection.
Table2.1:TMPbaselineperformanceonheld-outhiringdata.
Metric Value
AUConheld-outset 0.335
MeanTMPscore,hiredcandidates 55.4
MeanTMPscore,rejectedcandidates 74.5
Hiringmanageroverriderate ≈85%
AnAUCof0.335meansthesystemisworsethanarandomranking. Itdoesnotmerely
failtodiscriminate;itdiscriminatesinthewrongdirection. Rejectedcandidatesreceivea
meanscoreof74.5whilehiredcandidatesreceive55.4,meaningthesystemisconfidently
surfacingthewrongpeople. The85%overriderateistheobservableconsequence: hiring
managers have learnednot totrusttherankedlistandapplytheirownjudgement instead,
defeatingthepurposeofautomationatscale.
The root cause is structural. Keyword matching treats all skills written in an SO as
equallyimportant,treatsallstatedproficienciesasequallyreliable,andhasnomechanism
to learn from the outcomes of past decisions. It cannot distinguish anchor skills from
incidental mentions,cannot recognise adjacentskills as partialfits, and cannotcorrect
forprofileinflation. Theselimitationsarenotcorrectablebytuningtheexistingsystem;
theyrequireafundamentallydifferentapproach.
7

2.4 FORMALPROBLEMDEFINITION
TheTalent IntelligenceEngine addressesfivedistinctoperational problemscovering the
fullscopeoftalentallocationatCognizant.
Problem 1: Service Order to candidate ranking. Given a new Service Order and a
poolofavailablecandidates,whichcandidatesaremostlikelytobeselectedbythehiring
manager,andinwhatordershouldtheybepresented?
Problem 2: Employee to opportunity matching. Given an employee, which open
Service Ordersare most suitedto their skillsand preferences, and how shouldthese be
rankedtosupportinternalmobility?
Problem 3: Upskilling prioritisation. Given an employee and a target role or job
archetype, which skills should theydevelop first to mostimprove their hiring prospects,
andhoweasilycanthoseskillsbeacquiredgiventheircurrentprofile?
Problem 4: Organisational demand forecasting. Given the incoming pipeline of
Service Orders, which job archetypes face projected supply shortfalls, which specific
skillsarethebottlenecks,andwhichemployeescouldberedeployedorupskilledtoclose
thegapbeforeitbecomescritical?
Problem5: Replacementsourcing. Whenanemployeeinacriticalroledeparts,which
availableemployeesmostcloselymatchthedepartingemployee’sskillprofileforthat
role,andhowquicklycan areplacementbeidentifiedwithoutstartingtheSOprocess
fromscratch?
2.5 THETWO-LEVELVIEW:LOCALMATCHINGANDGLOBAL
ALLOCATION
Thefiveproblemsoperateattwocomplementarylevels. Problems1through3arelocal
matching problems: they evaluate the fit between a single employee and a single role,
8

oridentifythemostvaluableskilldevelopmentpathforasingleemployee. Problems4
and5areglobalallocationproblems: theyreasonaboutthefulldistributionofsupply
anddemandacrosstheorganisationsimultaneously.
Thisprojectfocusesprimarilyonthelocalmatchinglevel,whereempiricalevaluation
against historical data is possible. The global allocation use cases are fully specified
andreadyfordeploymentbuthavenotbeenevaluatedagainstlivedata,whichrequires
integration with Cognizant’s production systems. The architecture is designed so that
localmatchingscoresfeeddirectlyintoanyglobalallocationlayeraddedinsubsequent
work.
2.6 SCOPEANDLIMITATIONS
The system operates on Cognizant’s historical Service Order records and candidate
proposal outcomes. TheSupply Intelligence module’s project history correction is built
andvalidatedonsyntheticandopen-sourceworkforcedata;calibrationtoCognizant’s
internalprojectlogsisadeployment-phaseprioritydiscussedinChapter6.
TheevaluationreportedinChapter5isbasedonheld-outhistoricaldataandcomparesthe
systemagainsttheTMPbaselineonthesamedata. Itdoesnotincludealivedeployment
trial,whichwouldrequireintegrationworkbeyondthescopeofthisproject.
9

CHAPTER 3
LITERATURE REVIEW
3.1 TALENTMATCHING:ACADEMICFOUNDATIONS
The problem of matching people to work has been studied across operations research,
recommendersystems,andHRanalytics.
Classical operations-research models treat staffing as a bipartite assignment problem
wherealgorithms suchasthe Hungarianmethodfind optimalworker-task pairsgiven a
known compatibility score. In internal talent allocation the score is precisely what is
missing,whichhaspushedthefieldtowardlearning-basedmethodsthatestimatefitfrom
dataandfeedthoseestimatesintoassignmentmodels.
Most job recommender systems fall into two families: content-based approaches that
compare candidate and job text, and interaction-based approaches that learn from
historical applications and hires C¸elik Ertug˘rul and Bitirim (2025). Content-based
systems represent candidates and postings in a structured skill space and rank by
similarity; some cluster job profiles and rank candidates within clusters to improve
scalabilityMhamdietal.(2020). Interaction-basedmethodsrequirelargedatasetsmore
typicalofpublicjobplatformsthaninternalstaffingsystems.
More recentwork learnsperson-job fitdirectly fromhistorical hiringoutcomes. Zhu et
al.Zhuetal.(2018)proposeabipartiteneuralnetworkthatlearnsjointrepresentations
ofcandidatequalificationsandjobrequirementsfromhistoricalapplications,identifying
notonlywhetheracandidatefitsarolebutwhichspecificrequirementsaresatisfied. The
principlethathiringoutcomescarryrichersignalaboutfitthanjobdescriptionsalone
directlymotivatestheper-archetypeRandomForestapproachinModule1A.

Skill-awareapproachestreatskillsasfirst-classobjectsratherthantexttokens,mapping
profilesinto astructured skillspace usingtaxonomiessuch asO*NET U.S. Department
ofLabororESCOandmatchingonoverlapandrelatednessratherthankeywordpresence.
Theconsensusisthateffectivetalentmatchingbenefitsfromsharedskillvocabulariesand
graph-based methodsforcapturing semanticrelationshipsbetween skillsC¸elikErtug˘rul
and Bitirim (2025), which motivates the canonical skill dictionary and Skill Graph in
thisproject.
3.2 INTERNALTALENTMARKETPLACESANDENTERPRISESYSTEMS
LargeenterprisesandHR-technologyvendorshavedevelopedinternaltalentmarketplaces
thatoperationaliseskill-basedmatchingatscale. Theseplatformsconnectemployeeswith
internalrolesandshort-termassignmentsusingAIrecommendationinbothdirections.
Deloittedescribesthemasatalentoperatingmodelenablingflexibleworkallocationand
rapidaccesstoskillsacrosstheorganisationGantchevaetal.(2020).
VendorssuchasGloatandEightfoldAIinferskillsfromemployeehistories,recommend
internal moves, and support career-pathing and succession planning Bersin (2020);
SmithSchoolof Business(2023). Recent implementationsextendtoAI careercoaching
tools that recommend learning paths and suggest roles based on inferred transferable
skillsBusinessInsider(2025). Theseexamplesconfirmthatskill-basedinternalmatching
isboth technically feasible andoperationallyvaluable, thoughnone ofthese platforms
addresses the specific failure mode this project targets: an incumbent system whose
scoresareinverselycorrelatedwithactualhiringoutcomes.
3.3 SKILLONTOLOGIESANDSKILLGRAPHS
A consistent skill language is a prerequisite for large-scale talent analytics. Public
frameworkssuch as O*NETU.S. Department ofLabor and ESCOprovide curated skill
andoccupationtaxonomiescontinuouslyupdatedfromjobincumbentsandoccupational
12

analysts,andserveastheexternalknowledgebasefortheSkillGraph’sLLM-bootstrapping
stageinthisproject.
Systemsbuilt onthese taxonomies constructskill graphs whoseedgesencode similarity,
co-occurrence, or prerequisite relationships. Recent work shows that large language
modelsareeffectivezero-shotmatchersforaligningfree-textskillmentionstostandardised
taxonomyentriesDecorteetal.(2023),andthatLLM-constructedHRknowledgegraphs
supportbothcandidate-jobmatchingandskillrecommendationButtetal.(2024). These
findings validatethe bootstrapping approach used inModule 1B and support grounding
the language model in external skill frameworks rather than relying on parametric
knowledgealone.
3.4 OPTIMISATIONANDWORKFORCEALLOCATION
Manystaffingproblemsarefundamentallyoptimisationproblemsrequiringallocationof
afinite workforce acrossmultipleprojects undercapacity, skill, andtimingconstraints.
Theoperations-researchliteratureaddressesthesethroughmixed-integerlinearprograms
thatexploitheterogeneousskillprofilesMourtzisetal.(2021)androbustmulti-skilled
scheduling under uncertainty Szwarc et al. (2024). Team formation work in social
networks similarly seeks teams that collectively cover required skills at minimum
cost Lappas et al. (2009); Salam et al. (2025). While not tailored to internal project
staffing, these models support the two-layer architecture underlying this project: a
matching layer that scores individual employee-role pairs and an optimisation layer that
selectsagloballycoherentallocation.
3.5 SUMMARYANDRESEARCHGAPS
Academic work establishes the value of learning from historical hiring outcomes and
modellingskillsexplicitly. Enterpriseplatformsdemonstratethatinternalmarketplaces
improvemobilityandutilisation. Optimisationliteratureprovidestheformalmachinery
13

forallocationunderconstraints.
The gaps this project addresses are specific. Most open research targets external
recruitment rather than internal project staffing, where the same candidate population
recursacrossmanyrolesandstructuredrejectionsignalsareavailable. Skillontologies
aretypicallyusedasstaticgenericassetsratherthancalibratedtoanorganisation’sactual
hiring behaviour. And no openly documented system couples a calibrated skill graph
withademandmodeltrainedonrealinternalhiringoutcomesandevaluatedagainsta
liveproductionbaseline. Thisprojectaddressesallthreegapsdirectly.
14

CHAPTER 4
SYSTEM ARCHITECTURE
4.1 OVERVIEW
TheTalentIntelligenceEnginereplaceskeyword-basedstaffingautomationwithadata-
driven pipeline that learns from historical hiring outcomes. Rather than treating the
staffing problem as a single matching function, the engine decomposes it into three
modules,eachaddressingadistinctstructuralfailureoftheincumbentsystem. Figure4.1
illustratestheoverallarchitecture.
Figure4.1:High-levelarchitectureoftheTalentIntelligenceEngine. Modules1and2
arebuiltinparallelfromashareddatafoundation. Module3consumesall
upstreamoutputsandservesfiveoperationalusecases.
ThethreemodulesaddressthestructuralproblemsidentifiedinChapter2:
• TheTMPtreatsalllistedskillsasequallyimportant. TheDemandIntelligence
module (Module 1A) fixes this by learning which skills actually predict hiring
outcomes per job archetype, using a global Random Forest with per-cluster
permutationimportance.
• The TMP performs exact keyword matching with no understanding of skill

relationships. TheSkillGraph(Module1B)fixesthisbyencodingsubstitutability
andprerequisiterelationshipsacross10,128canonicaltechnicalskills.
• TheTMPtakesstatedproficiencyatfacevalue. TheSupplyIntelligencemodule
(Module 2) fixes this by deriving a hireability prior and compatibility model
fromhistorical data, andapplying aproject historycorrectionto inflatedor stale
proficiencyclaims.
• The TMP produces a single keyword score with no contextual reasoning. The
Matching Engine (Module 3) fixes this by combining demand weights, graph-
basedtransfercredit,andtrainedsoft-adjustmenttermsintoasinglenormalised
interpretablescore,exposingfivedistinctoperationalquerymodes.
4.2 SHAREDDATAFOUNDATION
Twosharedartifactsareestablishedbeforeanymoduleisbuilt. Bothareproducedonce
andconsumedbyalldownstreamcomponents.
4.2.1 CanonicalSkillDictionary
Cognizant’s data contains the same skill described in dozens of surface variants:
“React.js”, “ReactJS”, “React (Frontend)”, and “React 18” all refer to the same
technology. Without normalisation, these variants fragment clusters, corrupt graph
edges,andmakeproficiencycomparisonsmeaninglessacrossemployees.
The canonical skill dictionary maps every observed skill string in the combined SO
and employee profile corpus to a unique skill id. All distinct skill strings are first
extractedandnormalisedbycase,whitespace,andversionsuffix. Near-duplicateclusters
arethenidentifiedusingalanguagemodel,whichgroupssemanticallyequivalentsurface
forms and proposes a canonical label for each cluster. Borderline cases are reviewed
manually, with particular care taken not to conflate skills that are superficially similar
but functionally distinct, such as Java and JavaScript. The resulting dictionary covers
over 99% of skill strings in the corpus and serves as the shared vocabulary across all
threemodules.
16

4.2.2 DataAudit
Beforebuildinganymodel,theavailabledataisprofiledtogroundallsubsequentdesign
choices in observed characteristics. The corpus covers 35,163 Service Orders and
140,380candidateproposalswithhiredandrejectedoutcomes,includingPM-assigned
rejectionreasonswhereavailable.
A critical finding fromthe audit is that 57% of candidaterejections are logistical rather
thanskill-based: therolewasfilledbyanothercandidate,thecandidatewithdrew,orthe
SOclosedforadministrativereasons. Thisfigureshapestheentireevaluationstrategy.
Anymetriccomputedon thefullrejectionsetrewardsthesystemforlearning logistical
patternsratherthanskillfit. Theevaluationthereforeseparatelyreportsperformanceon
the subset of SOs with explicit skill-based rejection reasons, which is the appropriate
benchmarkforaskill-matchingsystem.
4.3 BUILDORDERANDMODULEDEPENDENCIES
The three modules are built in a defined sequence. The canonical skill dictionary and
data audit form Phase 0 and must exist before any module is built. Modules 1A, 1B,
and 2 are then built in parallel, each requiring only the Phase 0 artifacts. Module 3
is built last, once all three upstream modules are complete. A held-out evaluation set
comprising20%of historicalhiringdata,stratifiedbyyearandbusinessunit, isisolated
atthestartofPhase0andnotusedduringanymodule’sdevelopment,ensuringthatno
designchoiceisinformedbythefinalevaluationresults.
4.4 CROSS-MODULEDESIGNCONVENTIONS
Severalconventionsapplyuniformlytoensurecompatibilityandreproducibilityacross
modules. Skillsarealwaysreferencedbycanonicalskill id,neverbyrawstring,and
proficiencyisnormalisedto [0,1] throughout. Everymodelartifactisversionedwith
a timestamp and a hash of the input data, and all thresholds are recorded in a single
17

configurationfileratherthanhardcodedinmoduleimplementations. WithineachService
Order,skillscarryanAnchor(A),Supplementary(S),orUnspecified(U)tagassignedby
theprojectmanager;thistagisusedasafeatureindemandmodellingbutisnot treated
asareliableground-truthsignal.
4.5 SYSTEMINPUTSANDOUTPUTS
Table4.1summarisestheinputsconsumedandoutputsproducedbyeachmodule. The
outputsof Modules1and2 aretheinputsto Module3,whichproduces responsestothe
fiveoperationalusecases.
Table4.1:Inputsandoutputsofeachsystemmodule.
| Module    | PrimaryInputs |        | PrimaryOutputs           |       |                |
| --------- | ------------- | ------ | ------------------------ | ----- | -------------- |
| Module1A  | Service       | Orders | (skills, Per-SO          | skill | weight vector; |
| Demand    | proficiency,  | A/S/U  | tags, clusterassignments |       |                |
| Weighting | GRVB)         |        |                          |       |                |
Module1B Canonical skill list; historical Directed weighted graph
| SkillGraph | hiringfunnel |     | (substitutability, |     | prerequisite, |
| ---------- | ------------ | --- | ------------------ | --- | ------------- |
andco-occurrenceedges)
Module2 Employeeprofiles(statedskills, Hireability prior; compatibility
Supply proficiency, rate card, bench model; corrected skill vectors;
| Intelligence | duration,availability) |     | HRverificationflags |     |     |
| ------------ | ---------------------- | --- | ------------------- | --- | --- |
Module3 Outputs of 1A, 1B, 2; runtime Ranked candidate lists; skill
| Matching | query |     | gap reports; | demand | forecasts; |
| -------- | ----- | --- | ------------ | ------ | ---------- |
Engine lookalikeresults
18

CHAPTER 5
DEMAND INTELLIGENCE
5.1 PURPOSEANDDESIGNRATIONALE
The Demand Intelligence module addresses the core failure of the TMP: treating all
skillslistedinaServiceOrderasequallyimportant,withnomechanismtolearnfrom
past hiring decisions. The module learns from historical Service Orders and their
hiring outcomes which skills actually predict whether a candidate is selected. It does
soatthelevelofjobarchetypesratherthanindividualSOs,recognisingthattheskills
distinguishing a strong Java microservices developer from a rejected one are entirely
different from those that matter for a Power BI analyst. A single global model cannot
capturebothsignals.
The module has twosub-components built independently and consumed together by the
MatchingEngine. Module1AclustersSOsintojobarchetypesandderivesper-cluster
skillimportanceweightsfromaglobalRandomForesttrainedonthehistoricalselection
funnel. Module1Bencodessubstitutabilityandprerequisiterelationshipsacross10,128
canonicaltechnical skills,providing theinfrastructureforsoftmatching andupskilling
recommendations.
5.2 MODULE1A:DEMANDWEIGHTING
5.2.1 SOVectorisation
Each Service Order is vectorised as a sparse feature vector over the canonical skill
space. Rather than treatingskills as binary presence indicators,eachskill 𝑘 in SO 𝑠 is
representedbyitsrequiredproficiencyvalue. Skillsaretaggedbytheprojectmanageras
Anchor(mandatory),Supplementary(optional),orUnspecified. Sincethesetagsreflect
PMintentratherthanverifiedsignal,allskillsaretreateduniformlyduringvectorisation

Figure5.1:TheDemand Intelligence pipelinefrom rawService Orderstoper-SOskill
importanceweights.
andthemodelisallowedtolearntheirrelativeimportancefromhiringoutcomesdirectly.
Aftercanonicalisation,thedemand-sidecorpusyields9,234distinctskillfeaturesacross
the 35,163 SOs; the full canonical vocabulary across both demand and supply sides
covers10,128uniqueskills.
5.2.2 DimensionalityReduction
The skill space is high-dimensional and sparse. Dimensionality is reduced using
TruncatedSingular Value Decomposition,with thenumber ofcomponents chosen atthe
pointwheremarginalvarianceexplaineddropsbelow1%per100additionalcomponents.
Thisyields900componentscapturing90.9%ofvarianceintheSOcorpus.
5.2.3 ArchetypeClustering
ServiceOrdersareclusteredintheSVD-compressedspaceusingK-Meanswithcosine
distance,achievedbyL2-normalisingtheSVDvectorsbeforeapplyingstandardK-Means.
The objectiveis to group SOs withsimilar skill profiles intocoherent job archetypes so
thatper-clusterimportanceweightsreflectthesignalrelevanttoaspecificroletype.
𝐾 issweptfrom50to 250instepsof10. Foreachvalue,silhouettescore, GRVBpurity
(thefractionofeachclusterdominatedbyasingleGrade-Role-Vertical-BusinessUnit
20

combination),andpracticepurityareevaluatedalongsideatwo-passcosinereassignment
stability check. The final value 𝐾 = 220 is chosen at the knee of the silhouette curve,
withmedianGRVBpurityexceeding0.6andmedianpracticepurityexceeding0.7.
Theclusteringisvalidatedbeforeweightextractionbegins: silhouettescoresarechecked
inaggregateandpercluster,GRVBpurityiscomputedforeachcluster,andcentroidsare
inspectedmanuallytoconfirmthattop-loadingskillsdescribeacoherent,recognisable
roletype.
Table 5.1 shows a sample of discovered archetypes. These emerge purely from skill
structurewithnoadministrativelabelsused. Practiceconcentration,thefractionofeach
cluster’sSOsattributabletoasingleCognizantCentreofExcellence,reachesamedian
of76%acrossallclusters,confirmingthattheskill-basedarchetypesalignstronglywith
Cognizant’sinternalorganisationalstructure.
Table5.1:Sampleofjobarchetypesdiscoveredbytheclusteringpipeline,namedpost-hoc
byinspectingclustercentroids.
Archetype ServiceOrders
JavaMicroservices 871
SeleniumQAAutomation 845
SalesforceDevelopment 528
Databricks/DataEngineering 399
PowerBIAnalytics 355
5.2.4 GlobalRandomForestandPer-ClusterImportanceWeights
Asingleglobal RandomForest istrainedonthe fullhistoricalhiring funnelacrossall
archetypes. Eachtraininginstanceisonecandidateproposal: featuresarethecandidate’s
canonical skill vector and the label is 1 if hired and 0 if rejected. Class weighting
(class weight=‘balanced’) handles the hire/reject imbalance inherent in staffing
data. ModelqualityisestimatedusingOut-of-Bag(OOB)scoring.
Per-cluster skill importance weights are then derived from this global model using
21

permutation importance restricted to each cluster’s vocabulary: onlythe skills appearing
in that cluster’s SOs are permuted, isolating the discriminating signal relevant to that
specificroletype. Per-clusterRFtrainingwastestedbutproducedmeanwithin-cluster
AUCof 0.50–0.54 due to insufficientcluster-levelsample sizes, and was notused in the
finalsystem.
Forthe59of220clustersthataresingle-class,toosparse,orcatchall,globalimportances
areusedasafallbackatscoringtime.
5.2.5 WeightBlending: DiscriminationandPrevalence
Pure permutation importancehas a known artefact: skillsthat are universally required
withinaclusterreceivenear-zeroimportancebecausetheydonotdiscriminatebetween
hired andrejected candidates, sinceeveryone in thecluster hasthe skill. Yet theseskills
areclearlyessentialtotherole.
Toaddressthis,thefinalweightschemeblendsdiscriminationandprevalence:
𝑤 𝑘 = 𝛼 ·𝑤 discrimination,𝑘 + (1−𝛼) ·𝑤 prevalence,𝑘 (5.1)
where 𝑤 isthepermutationimportanceforskill 𝑘 restrictedtothecluster’s
discrimination,𝑘
vocabulary,and 𝑤 isthenormalisedfrequencywithwhichskill 𝑘 appearsin
prevalence,𝑘
thecluster’sSOs.
Theblendcoefficient 𝛼 = 0.3wasselectedbysweeping 𝛼 from0.0to1.0andvalidating
against the A>S>U hierarchy gate, which requires at least 75% of clusters to show
AnchorweightsexceedingSupplementary,whichinturnexceedUnspecified. Table5.2
summarisesthesweep. At 𝛼 = 0.3,thepassrateis81.5%andwithin-SOAUCisatits
peakacrossthesweeprange.
Coverage: 161 of 220 clusters have per-cluster blend weights. The remaining 59 fall
backtoglobalimportancesatscoringtime.
22

Table5.2: 𝛼-sweepresults. 𝛼 = 0.3selectedastheprimaryweightscheme.
|                         |                     | 𝛼   | A>Spassrate | Within-SOAUC |
| ----------------------- | ------------------- | --- | ----------- | ------------ |
|                         | 0.0(pureprevalence) |     | 92.6%       | 0.5135       |
|                         |                     | 0.1 | 93.5%       | 0.5110       |
|                         | 0.3(selected)       |     | 81.5%       | 0.5115       |
|                         |                     | 0.5 | 75.0%       | 0.5101       |
| 1.0(purediscrimination) |                     |     | 43.5%       | 0.5087       |
5.2.6 RuntimeSO-to-WeightsFunction
When a new SO arrives at runtime, it is vectorised, compressed via the saved SVD
transformer,andassignedtothenearestclustercentroidbycosinesimilarity. Thecluster’s
weightvectoristhenpersonalised by scalingeachskill’sweightbytheratio oftheSO’s
requiredproficiencytothecluster’saverageproficiencyforthatskill,cappedat2×. If
the maximum cosine similarity to any centroid falls below 0.3, the SO is flagged as a
novelarchetypeandtheglobalfallbackweightsareused.
5.3 MODULE1B:SKILLGRAPH
5.3.1 Purpose
Exactskillmatchingtreatseveryskillasanisland: acandidatewithKotlinscoreszero
credit for aJavarequirementevenwhen the two are largely interchangeable inpractice.
TheSkillGraphaddressesthisbyencodingtypeddirectedrelationshipsbetweenskills.
Each edge carries a in [0,1]: the partial credit a candidate holding
|     | transfer | score |     |     |
| --- | -------- | ----- | --- | --- |
skill 𝐴 receiveswhen anSO requiresskill 𝐵. Thegraph isasymmetric bydesign, since
thetransferfromamoregeneralskilltoamorespecificonediffersfromthereverse.
5.3.2 GraphConstruction
Thegraphcovers10,128canonicalskillsandwasconstructedthroughfourstages.
Stage 1: LLM-enriched skill descriptions. Each canonical skill was sent to a large
languagemodeltogenerateastructureddescriptioncoveringitstype,ecosystemcontext,
23

commonaliases,andaparagraphofrolecontextsandco-occurringtechnologies. These
descriptions are deliberately SO-agnostic, describing the skill itselfrather than its usage
inCognizant’sspecificroles.
Stage 2: Dense embeddings and candidate pairs. Enriched descriptions were
embedded using (1024 dimensions). For each skill, the top-100
voyage-4-large
nearest neighbours by cosine similarity above a threshold of 0.65 were retained as
candidate edges, yielding approximately 843,000 pairs. Pairs with cosine similarity
≥ 0.95 were separated into a synonym table rather than directed edges, forming 940
synonymclustersacross2,205canonicalIDs.
Foreachskillanditscandidateneighbours,alanguage
Stage3: LLMedgejudgment.
model was prompted to assign a relationship type, a transfer score in [0,1], a
confidencevalue,andanatural-languageexplanation. Processingcovered18,499batches
withzeroerrors,producing843,215validedgesaftervalidation.
|     | A systematic | model | error was identified | in which |
| --- | ------------ | ----- | -------------------- | -------- |
Stage 4: Direction correction.
specific-to-general edges were sometimes tagged in the wrong direction. A two-pass
correctionwasapplied: first,threedeterministicrulesbasedonecosystemmembership
(15,396flips);then,anLLMverificationpassonremainingmid-tiersuspiciousedges
(83.1%ofthosereviewedwerecorrected).
Table5.3summarisesthefinalgraph.
Table5.3:Skillgraphstatisticsafterconstructionanddirectioncorrection.
| Edgetype     |      | Count   | %     |     |
| ------------ | ---- | ------- | ----- | --- |
| substitute   | of   | 131,581 | 17.7% |     |
| prerequisite | for  | 119,309 | 16.0% |     |
| co occurs    | with | 471,004 | 63.3% |     |
| Total        |      | 743,912 |       |     |
Atmatchingtime,allskillsinasynonymclusterarecollapsedtotheclusterrepresentative
24

viaaredirectlookup,sosurfacespellingvariantsneverpenaliseacandidate.
AnempiricaldiagnostictestedasubsetofedgesagainstCognizantallocationoutcomes.
The LLM-assigned transfer score did not correlate with empirical lift across score
buckets, consistent with the finding that 57% of rejections are logistical rather than
skill-based. The graph was not modified based on this diagnostic; applying lift-based
weightswouldimportthesamelabel-matchingbiasestheengineisdesignedtoovercome.
5.3.3 EdgeSemanticsfortheMatchingEngine
Foracandidate–SOpairwheretheSOrequiresskill 𝐵 andthecandidateholdsskill 𝐴
butnot 𝐵:
• A substitute of edge from 𝐴 to 𝐵 indicates that 𝐴 is interchangeable with 𝐵
for hiring purposes. The candidate receives partial credit equal to the edge’s
transfer score.
• A prerequisite for edge from 𝐴 to 𝐵 indicates that 𝐴 covers the conceptual
foundationof 𝐵. Thecandidatereceivespartialcredit,typicallylowerthanadirect
substitute.
• A co occurs with edge indicates the two skills are commonly used together.
Partialcreditisappliedatalowerrate.
Synonym pairs are treated as identical at matching time and receive full credit. Only
one-hop traversal is used by default; deeper chains are not applied unless explicitly
configured.
5.4 EVALUATIONANDRESULTS
5.4.1 ExperimentalSetup
Evaluation uses the held-out set of 670 Service Orders isolated in Phase 0, not used
in any clustering, training, or hyperparameter selection. For each SO, all proposed
candidatesarescoredbyboththeTMPandtheengine,andtherankoftheactually-hired
candidate is recorded. Three metrics are reported: Precision@3 (P@3), whether the
hiredcandidateappearsinthetop3;MeanReciprocalRank(MRR),thereciprocalofthe
25

hired candidate’srank averaged across SOs; and AUC, the probability that arandomly
chosen hired candidate is ranked above a randomly chosen rejected one. Results are
reported on both the full 670-SO set and the 288-SO subset with explicit skill-based
rejectionreasons,whichisthemoreappropriatebenchmarkforaskill-matchingsystem.
5.4.2 BaselineComparison
Table5.4reportsresultsonthefullheld-outsetandTable5.5ontheskill-basedsubset.
Table5.4:Evaluationonthefullheld-outset(670SOs).
| System                   | P@3 MRR     | AUC   |
| ------------------------ | ----------- | ----- |
| TMP(incumbent)           | 0.474 0.245 | 0.335 |
| TalentIntelligenceEngine | 0.715 0.594 | 0.604 |
Table5.5:Evaluation on skill-based decisions only (288 SOs). This is the primary
benchmarkforaskill-matchingsystem.
| System                   | P@3   | MRR   |
| ------------------------ | ----- | ----- |
| TMP(incumbent)           | 0.582 | 0.356 |
| TalentIntelligenceEngine | 0.821 | 0.645 |
5.4.3 ModelQualityandWeightValidation
Table5.6reportsglobalRFmodelqualityandthedistributionofcluster-levelOOBAUC
scores.
Table5.6:RF model quality. Global OOB AUC is computed on the full proposal
population; cluster-level OOB AUC reflects within-cluster performance
usingtheglobalmodel’spermutationimportancesrestrictedtoeachcluster’s
vocabulary.
| Metric                      | Value         |     |
| --------------------------- | ------------- | --- |
| Globalcross-validatedAUC    | 0.6159±0.0013 |     |
| MeanclusterOOBAUC           | 0.6149        |     |
| Strongclusters(OOB≥0.70)    | 16            |     |
| Moderateclusters(0.60–0.69) | 77            |     |
| Reliableclusterstotal       | 93            |     |
26

TheAUCof0.62ismoderateratherthanstrong,whichisexpectedgiventhatasubstantial
fraction ofhiring decisions aredrivenbylogistical factors thatno skill-basedsystem can
learn. Thesignalisgenuineandconsistentacrossfolds,confirmingthatskillsdopredict
hiring outcomes and that the model captures that signal reliably. Further validation
comes from the importance weights themselves: Anchor-tagged skills receive higher
meanimportanceweightsthanSupplementaryskills,whichinturnoutweighUnspecified
ones. ThisA>S>Uhierarchyholdsin81.5% ofclusterswithnostatisticallysignificant
inversions,confirmingthatthemodelislearningskillimportanceconsistentwithstated
PMintentratherthannoise.
5.4.4 ResidualGapAnalysis
Theanalysisrevealstwostructuralreasonswhytheenginedoesnotfullyclosethegap
againstTMPonthecompleteevaluationset. First,supply-sideprofilenoisemeanscorrect
demandweightsareappliedtoincorrectcandidateprofiles;inflatedstatedproficiencies
score candidates high on skills that should not qualify them. Module 2, described in
Chapter6,addressesthisthroughprofilecorrectionandahireabilityprior. Second,exact
skillmatchingmissesqualifiedcandidateswhoholdadjacentratherthanidenticalskills.
Module 3, described in Chapter 7, integrates graph-based substitution credit into the
finalscoretorecoverthesecandidates.
27

CHAPTER 6
SUPPLY INTELLIGENCE
6.1 PURPOSEANDDESIGNRATIONALE
The Supply Intelligence module canonicalises raw employee skill profiles against the
shared skill vocabulary, encodes operational attributes for scoring and filtering, and
computes an effective proficiency signal that reduces the impact of inflated or stale
self-reportedprofiles.
Statedproficiencyona1–5scaleisself-reportedandrarelyupdated,givingemployeesan
incentivetoinflateratings. Themoduleaddressesthisthroughthreecomponents. First,
ahireabilitypriorderivedfromtheglobalRandomForestcapturesacandidate’sgeneral
likelihoodofbeingallocatedbasedontheirskill profilealone. Second,acompatibility
model captures logistical fit between a candidate and a specific SO. Third, a profile
correctionmechanismusesprojecthistorytodetectandflaginflatedorstaleproficiency
claims,withathree-tiergatingstructurethatpreservesHRoversight.
Thearchetype hiringhistory correction originally plannedas asecond correctionsignal
wasinvestigatedbutdidnotproduceameasurableimprovementinrankingqualityon
theheld-outsetandwasnotincludedinthefinalsystem.
6.2 SKILLCANONICALISATION
Everystatedskillstringismappedtoacanonicalskill idusingtheshareddictionary
fromPhase0(Section4.2). Coverageisvalidatedwithatargetofover99%ofstrings
resolvingtoacanonicalentry;unmappedstringsareroutedtoareviewqueueratherthan
silentlydropped.

6.3 EMPLOYEEVECTORISATION
Each employee is represented as a sparse vector over the canonical skill space with
theirstated1–5proficiencyasthevalueateachclaimedskilldimension. Skillsabsent
from the profile are absent from the vector. The original stated vector is preserved as
stated skill vectorsothatdownstreamexplanationscanshowwhattheemployee
claimedalongsidetheeffectivevaluepassedtotheMatchingEngine.
Non-skilloperationalattributesareencodedatthesamestage:
Normalised within the employee’s grade and role band, with both the raw
Pay rate
valueandwithin-bandpercentilestoredforfilteringagainstSObudgetconstraints.
Availability
Benchemployeesreceiveascoreofmin(bench days/90, 1.0),increasing
with bench duration and capped to prevent extreme values. Active employees
receiveascorederivedfromtheirproject’sexpectedenddatewhereavailable.
Encodedasa categoricalregion label andcoordinatepair,supporting hard-
Location
filterandsoft-scoringusecases.
Structuredconstraintscoveringpreferredlocations,travelwillingness,and
Preferences
projecttypepreferences,appliedashardfiltersorsoftadjustmentsatscoringtime.
6.4 HIREABILITYPRIORANDOPERATIONALCOMPATIBILITY
6.4.1 HireabilityPrior
The hireability prior captures a candidate’s general likelihood of being allocated,
independentlyofanyspecificrole. TheglobalRandomForesttrainedinModule1Aon
the full proposal population is repurposed here: its predicted probability ℎˆ ∈ [0,1]
𝑐
serves as a role-agnostic signal of candidate quality based on skill profile alone.
PopulationOOBAUCforthismodelis0.7073.
30

Atscoringtime,thehireabilitypriorentersasamultiplicativesoftadjustmentalongside
thecompatibilityscore:
score(𝑐,𝑠) = demand match(𝑐,𝑠) × (1+ 𝛽 · ℎˆ 𝑐 ) × (1+𝛾 · 𝜅ˆ 𝑐𝑠 ) (6.1)
where 𝛽 and 𝛾 are optimised on the training set by cross-validation. This formulation
ensures that skill match is the primary signal; the hireability and compatibility terms
scaleitupordownbutcannotcompensateforanear-zerodemandmatch.
6.4.2 OperationalCompatibilityPrior
Tencandidate–SOpairfeaturesareencodedforeachproposal: gradealignment,location
match, vertical alignment, practicealignment, and consentstatus, alongwith interaction
terms. A Logistic Regression trained on historical proposal outcomes produces a
compatibility score 𝜅ˆ ∈ [0,1]. Hard filters such as consent status Not Interested
𝑐𝑠
are applied as pre-filters before scoring; the compatibility model captures the softer
logisticalsignalsthatremainafterfiltering.
6.5 EFFECTIVEPROFICIENCYCOMPUTATION
6.5.1 ProjectHistoryCorrection
For each project in which skill 𝑘 appears, a language model grounded in external
skill taxonomies and task complexity frameworks (Stack Overflow tag data, O*NET
occupationaldescriptors)receivestheprojectworkdescriptionandskillnameandreturns
anestimatedproficiencyonthe1–5scale. Theproject-historyestimateis:
𝑝 proj,𝑘 = max LLM-assess(𝑘, desc 𝑡 ) (6.2)
𝑡:𝑘∈𝑡
Themaximumreflectsthatdemonstratedpeakcapabilityistheappropriatestaffingsignal.
Thisactivatesonlywhereatleastoneprojectrecordexistsforskill 𝑘.
Theeffectiveproficiencyisthentakenasthemaximumoftheproject-historyestimate
31

andthestatedvalue:
|               |     | 𝑝                           | max(cid:0)𝑝 | , 𝑝 (cid:1) | (6.3) |
| ------------- | --- | --------------------------- | ----------- | ----------- | ----- |
|               |     | effective,𝑘                 | = proj,𝑘    | stated,𝑘    |       |
| fallingbackto | 𝑝   | wherenoprojectrecordexists. |             |             |       |
stated,𝑘
6.5.2 Three-TierHRVerificationGating
Thegapbetweenstatedandproject-historyproficiencyiscomputedonthe1–5scale:
|     |     | Δ𝑘  | = 𝑝 −  | 𝑝        | (6.4) |
| --- | --- | --- | ------ | -------- | ----- |
|     |     |     | proj,𝑘 | stated,𝑘 |       |
Thecorrectionisappliedthroughathree-tiergatingstructurebasedonthemagnitude
anddirectionofthegap:
|                     | Smalldeltaswhere|Δ𝑘        |     |     | 0.5. Theeffectiveproficiencyisupdated |     |
| ------------------- | -------------------------- | --- | --- | ------------------------------------- | --- |
| Tier 1 (auto-apply) |                            |     | | ≤ |                                       |     |
| silently.           | Nonotificationisgenerated. |     |     |                                       |     |
Tier 2 (apply with notification) Moderate deltas where 0.5 < |Δ𝑘 | ≤ 1.0. The
correctionis appliedandthe associateisnotified sotheyare awaretheireffective
profilehasbeenadjusted.
|              |                | Largedeltaswhere|Δ𝑘 |     | | > 1.0,oranycasewhere | 𝑝 <    |
| ------------ | -------------- | ------------------- | --- | ---------------------- | ------ |
| Tier 3 (hold | for HR review) |                     |     |                        | proj,𝑘 |
𝑝 by more than 1.0, indicating a potentially inflated claim. The profile is
stated,𝑘
heldpendingHR reviewbeforebeing usedinaliveproposal. Upgradesarenever
auto-applied.
The flag record includes the stated value, project-history estimate, and the specific
projectevidencebehindtheestimate. TheMatchingEnginescoresusing 𝑝 while
effective
| displaying | 𝑝 alongsideittothehiringmanager. |     |     |     |     |
| ---------- | -------------------------------- | --- | --- | --- | --- |
stated
6.6 VALIDATION
The hireability prior and compatibility model are validated through ablation within
the Matching Engine evaluation in Chapter 7: AUC is reported with each component
32

removedinturntoisolateitscontribution.
The profile correction mechanism is demonstrated on three synthetic scenarios
representingdistinctfailuremodesinself-reportedprofiles: aninflatedproficiencyclaim
unsupported by project history, an under-claimed profile where project work shows
depth beyond the stated level, and a stale profile where a high-rated skill has not
appearedinrecentprojectwork. CalibrationtoCognizant’sinternalprojectlogsremains
adeployment-phasepriority.
33

|          | CHAPTER |     | 7           |     |     |     |
| -------- | ------- | --- | ----------- | --- | --- | --- |
| MATCHING | ENGINE  | AND | OPERATIONAL |     | USE |     |
CASES
7.1 PURPOSEANDDESIGNPHILOSOPHY
The Matching Engine is the operational layer of the Talent Intelligence Engine. It
consumes per-SO skill weights from Module 1A, the Skill Graph from Module 1B,
andeffectiveemployeeprofilesfromModule2,andproducesresponsestofivedistinct
operationalqueries. Everyquerymodeisadifferentinvocationofthesameunderlying
scorefunctionwithnoper-use-caseretraining.
Thedesignreflectstwoprinciples. First,asinglescorefunctionthatisunderstoodand
validatedispreferableto fiveseparatemodelsthatcannotbejointlydebugged. Second,
everyscoremustbedecomposable: ahiringmanagerviewingarecommendationmustbe
abletoseeexactlywhichskillsmatched,whichadjacentskillscontributedviasubstitution,
andwhatcontextualadjustmentswereapplied.
7.2 THECORESCOREFUNCTION
Skillsarethereasonastaffingorderexists. Acandidatewithnomatchingskillsscores
zeroregardlessofseniorityorlocation. Everyothersignalmodifiesthebaseskillscore;
itdoesnotreplaceit.
Foracandidate 𝑐 andaServiceOrder 𝑠 belongingtoarchetypecluster 𝑘,thescoreis:
| score(𝑐,𝑠) | demand match(𝑐,𝑠) |     | (1+ | ℎˆ (1+𝛾 | 𝜅ˆ     | (7.1) |
| ---------- | ----------------- | --- | --- | ------- | ------ | ----- |
|            | =                 |     | × 𝛽 | · 𝑐 ) × | · 𝑐𝑠 ) |       |
ℎˆ
where is the hireability prior from Module 2, 𝜅ˆ is the compatibility score from
| 𝑐   |     |     | 𝑐𝑠  |     |     |     |
| --- | --- | --- | --- | --- | --- | --- |
Module 2, and 𝛽, 𝛾 are optimised on the training set by 5-fold cross-validation to

maximiserankingAUC.Thedemandmatchcomponentis:
∑︁
|     | 𝑤(skill, | 𝑘) ·credit(𝑐, | skill, 𝑠) |
| --- | -------- | ------------- | --------- |
skill∈𝑠
demand match(𝑐,𝑠) (7.2)
|     | = ∑︁ |     |     |
| --- | ---- | --- | --- |
𝑤(skill, 𝑘)
skill∈𝑠
where 𝑤(skill,𝑘) isthearchetype-levelblendweightfromModule1Apersonalisedfor
theSO’s proficiencydemands. Normalisingby thesumof weightsensuresthe demand
match lies in [0,1] and is comparable across SOs with different numbers of required
skills.
Thecreditfunctionforeachrequiredskillis:
| (cid:18)𝑝 (skill) | (cid:19) |     |     |
| ----------------- | -------- | --- | --- |
  eff,𝑐
| min | , 1 |     | if 𝑐 holdsskilldirectly |
| ---- | --- | --- | ----------------------- |

|   𝑝 (skill) |     |     |     |
| ------------- | --- | --- | --- |
 𝑠
credit(𝑐, skill, 𝑠) =
|                  |               | (cid:18) 𝑝 | (𝑎) (cid:19)  |
| ---------------- | ------------- | ---------- | ------------- |
|                |               | eff,𝑐      |               |
|  max transfer(𝑎 | → skill) ·min |            | , 1 otherwise |
|                |               | 𝑝 (skill)  |               |
| 𝑎∈𝑐.skills      |               | 𝑠          |               |
 (7.3)
where 𝑝 (·) isthecandidate’seffectiveproficiencyfromModule2, 𝑝 (·) istheSO’s
eff,𝑐 𝑠
requiredproficiencyonthe1–5scale,andtransfer(𝑎 → skill) isthetransfer score
onthedirectedgraphedgefromskill 𝑎 totherequiredskill. Graphtransferscoresare
boundedbelow1.0byconstruction,ensuringasubstituteisnevertreatedasequivalentto
adirectmatch. Onlyone-hoptraversalisappliedbydefault.
Directmatchcreditiscappedat1.0: acandidatewithhigherproficiencythanrequired
doesnotreceiveextracredit, andover-qualificationononeskilldoesnotcompensatefor
gapselsewhere. Whereeffectiveproficiencyexceedstherequiredlevelbyasignificant
marginacrossmostskillsintheSO,anover-qualificationflagisattachedtotheresponse,
signalling to the hiring manager that this candidate may be better utilised on a more
seniorrole.
7.3 USECASE1: SERVICEORDERTOCANDIDATERANKING
Trigger: anewServiceOrderarrivesandmustbestaffed.
36

1. Pre-filter on hard constraints: location, pay band, availability, grade, consent
status,androlerequirementsspecifiedintheSO.
2. Assign to archetype using Module 1A’s runtime function: vectorise the SO,
compress via the saved SVD transformer, assign to the nearest cluster centroid,
andpersonalisetheweightvectorfortheSO’sproficiencydemands.
3. ScoreeveryremainingcandidateusingEquation7.1,combiningdemandmatch,
hireabilityprior,andcompatibilityscore.
4. Rank and return top-𝐾 with a per-candidate explanation covering total score,
per-skill credit breakdown, substitution contributions withthe contributing graph
edgesnamed,andallsoftadjustmentsapplied.
IftheSO’scosinesimilaritytoallclustercentroidsfallsbelowaconfigurablethreshold,
theglobalfallbackweightsareusedandtheresultisflaggedaccordingly.
7.4 USECASE2: EMPLOYEETOOPENROLERECOMMENDATION
Trigger: anemployeerequestsaviewoftheirbest-matchedopenServiceOrders.
ThepipelineissymmetrictoUseCase1. Theemployee’seffectiveprofilevectorisfixed
andthecorescorefunctionisevaluatedagainst allopenSOs. Hardfiltersderivedfrom
the employee’s preferences are applied first. The response includes ranked SOs with
per-skill credit breakdowns so the employee can see which skills drove the match and
wheregapsexist.
7.5 USECASE3: UPSKILLINGRECOMMENDATIONS
Trigger: anemployeeID,withanoptionaltargetSOorarchetypecluster.
Foragivenemployee,thesystemidentifieswhichskills,ifacquired,wouldmostimprove
theirscoreagainsttheirbest-matchedopenrolesoraspecifiedtargetarchetype. Foreach
skilltheemployeedoesnotcurrentlyhold,twoquantities arecomputed: the marginal
score gain from acquiring that skill at the archetype’s expected proficiency level, and
the reachability of that skill from the employee’s existing profile via the Skill Graph’s
37

prerequisite foredges. Therecommendationscoreforeachcandidateskillis:
rec score 𝑘 = 𝑤 𝑘 ·gap 𝑘 · max transfer(𝑎 → 𝑘) (7.4)
𝑎∈𝑐.skills
where 𝑤 is the archetype importance weight for skill 𝑘, gap is the shortfall between
𝑘 𝑘
the archetype’s expected proficiency and the employee’s current effective proficiency
(zeroifalreadyheld),andtransfer(𝑎 → 𝑘) isthegraphedgescorefromtheemployee’s
closest existing skill 𝑎 to skill 𝑘. Skills with no reachable path from the employee’s
current profilereceive alow recommendationscore regardlessof their importance. The
top-ranked skills are returned in order, giving the employee a prioritised upskilling
agenda.
7.6 USECASE4: ORGANISATIONALDEMANDFORECASTING
Trigger: ascheduledrun(weeklyormonthly),notquery-driven.
IncomingSOsintherecentpipelineareassignedtotheirnearestclusterandaggregatedas
demandperarchetype. Eachemployeeismatchedtotheirbest-fitclusterbyscoringtheir
profile against cluster centroids as synthetic SOs, with grade-appropriateness applied
as a filter so over-qualified employees are not counted as supply for junior archetypes.
Supplyperclusteristheavailableheadcountmeetingthegradefilter.
Asupply-demandratioiscomputedpercluster. Clusterswithratiobelow1.0areshortage
archetypes; clusters with surplus are candidates for redeployment. For shortage clusters,
thebottleneckskillswheresupplyfallsfurthestbelowdemandareidentified. Employees
inadjacentsurplusclusterswithhighgraphtransferscorestowardthosebottleneckskills
aresurfacedasupskillingcandidates,givingworkforceplannersaquantitativebasisfor
redeploymentandhiringdecisions.
Retrospectivevalidationrunstheforecastondatafromthestartofahistoricalwindow
andcomparespredictedshortagestoactualhiringpatternsobservedduringthatwindow.
38

7.7 USECASE5: LOOKALIKESEARCH
Trigger: adepartingemployeewhose replacementmust besourced withoutwaitingfor a
newSO.
The departing employee’s effective skill vector is taken from Module 2. All other
employeesarescoredbyweightedcosinesimilarityusingtheimportanceweightsfrom
thedepartingemployee’scurrentarchetypecluster,ensuringthesearchisfocusedonthe
dimensionsthatmatterforthevacatedrole. Hardfiltersongrade,availability,andpay
band are applied. The responseranks the top-𝐾 lookalikes with aper-skillcomparison
to the departing employee’s profile, highlighting strong matches and areas where the
replacementwouldneedtorampup.
7.8 ABLATIONRESULTS
Four ablationtestsisolate eachcomponent’scontributionbyremovingit fromthe full
systemandmeasuringthedropinAUContheheld-outset. Table7.1reportstheAUC
gainattributabletoeachcomponentagainsttheTMPbaselineof0.335.
Table7.1:Ablationresults: AUCgainoverTMPbaseline(0.335). Eachrowshowsthe
contributionofonecomponentwhenremovedfromthefullsystem.
Component AUCGain
Skillgraph(ContextualIntelligence) +0.090
Newscoringalgorithm +0.066
Hireabilityprior +0.065
Compatibilityprior +0.049
Totalgain +0.270
The skill graph contributes the largest single gain, confirming that the inability to
reasonaboutadjacentskillswastheprimaryfixablefailuremodeoftheTMPbeyondits
equal-weightingproblem. The hireabilityand compatibility priorstogether contribute
+0.114 AUC, validating the multiplicative soft-adjustment architecture over an additive
one.
39

7.9 ENGINEERINGCONSIDERATIONS
ClusterassignmentsandweightvectorsfortheopenSOsetarecachedandrecomputed
onlywhenSOschange. RFmodels,theSkillGraph,andclusterproficiencyprofilesare
loadedonceatservicestartup,ensuringcandidatescoringrunsefficientlyevenforlarge
candidatepools. Allscoringisdeterministicgiventheinputs,andeveryresponseistagged
withasnapshotidentifiercoveringtheversionsofallmodelartifactsused,supporting
fullreproducibilityforauditpurposes. Everyranked responseincludesacomplete score
decompositioncoveringper-skilldirectcredits,graphtransfercontributionswithedges
named,andallsoftadjustmentsapplied,sothatanyrecommendationcanbeexplained
andanyoverridecanberecordedforfuturemodelrefinement.
7.10 PROTOTYPEDEMONSTRATION
A working prototype of the system was built to demonstrate all five use cases to
Cognizant’sHRteam. Theprototyperunsontherealtrainedartifactsandusesasynthetic
candidate bench specifically engineered to make the system’s advantages over TMP
visibleandconcrete.
7.10.1 Structure
Theprototypehastwocomponents. AJupyternotebookperformsacell-by-cellsanity
check that all fourteen trained artifacts load correctly and that the scoring pipeline
produces the expected outputson the synthetic data. A Streamlitapplication built on top
ofit exposes thefiveuse casesas tabswitha plain-Englishinterface, notechnical scores
ormodulenamesvisibletotheuser.
7.10.2 SyntheticBenchDesign
Thesyntheticbenchcontainsapproximately200candidates: around30namedcandidates
eachengineeredtoexposeaspecificTMPfailuremode,plus170procedurallygenerated
fillerstogiverankingsrealistictexture. TherearethreenamedServiceOrdersandfive
fillerSOs.
40

ThenamedSOsarechosensothateachonesurfacestwoorthreeofthefailuremodes
listed in Table 7.2. The bench is not a random population; it is a curated argument.
EverynamedcandidateexiststotellonestoryaboutwhereTMPgoeswrongandhow
theenginecorrectsit.
7.10.3 TabLayout
Tab1: RankcandidatesforanSO.Theprimaryusecase. TMPrankingsandengine
rankings are shown side by side in the same view so the differences are immediately
visible. Each engine result shows plain-English reasons: which skills matched directly,
whichwerecreditedviagraphsubstitution,andwhichlogisticalsignalsapplied.
Tab2: CandidatevsopenSOs. Theinversequery. Givenoneassociate, rankallopen
SOsbyfit. Designedforthequestion: whereshouldthispersonbedeployed?
Tab 3: Lookalike search. Given a departing associate, find the closest replacements
on the bench using weighted skill similarity. Returns a ranked list with a per-skill
comparisonagainstthedepartingassociate’sprofile.
Tab 4: Upskilling opportunities. Given an associate and a target SO or archetype,
the skill graph is used as a navigation tool rather than a matching tool. The tab shows
missing skills, which of theassociate’s existing skills areprerequisites orsubstitutes for
eachgap(makingthegapsmallerthanitappears),andasuggestedlearningorderderived
fromprerequisite foredges.
Tab5: Profilecorrection. LabelledexplicitlyintheUIasConceptDemo—Pending
ProjectHistoryDatafromCognizant. Threesyntheticscenariosareshown: aninflated
proficiencyclaim(SpringBootlevel4claimed,projecthistorydoesnotsupportit),an
under-claimedprofile(SnowflakeandAirflowappearinprojecthistorybutareabsent
fromthestated profile),andastaleprofile (Cobollevel4claimedbutfouryears ofJava
workwithnoCobolactivity). Foreachscenariothethree-tiergatingdecisionisshown:
41

Table7.2:TMP failure modes demonstrated in the prototype, with the mechanism by
whicheachisexposed.
| Failuremode | Howitisexposed |     |     |     |     |     |     |
| ----------- | -------------- | --- | --- | --- | --- | --- | --- |
Spelling / non-canonical Candidatelists“Reactjs”;SOrequires“React.js”. TMP
| name | scores | zero. The engine |     | canonicalises |     | via | synonym |
| ---- | ------ | ---------------- | --- | ------------- | --- | --- | ------- |
redirectsandgivesfullcredit.
Substitutableskill SO requires Databricks; candidate has Spark and
|     | ADF. TMP   | scores       | zero. | The | engine | credits | via a |
| --- | ---------- | ------------ | ----- | --- | ------ | ------- | ----- |
|     | substitute | ofgraphedge. |       |     |        |         |       |
Prerequisitechain SOrequiresKubernetes;candidatehasstrongDocker
|     | andLinux.             | TMPscoreszero. |           | Theenginegivespartial |     |     |     |
| --- | --------------------- | -------------- | --------- | --------------------- | --- | --- | --- |
|     | creditviaprerequisite |                | foredges. |                       |     |     |     |
Proficiencymasquerade CandidateAclaimsfiveskillsatlevel1;CandidateB
|     | claims      | four skills at                      | level | 4. TMP | ranks | A higher | on  |
| --- | ----------- | ----------------------------------- | ----- | ------ | ----- | -------- | --- |
|     | rawoverlap. | Theengine’slinearratioformularanksB |       |        |       |          |     |
higher.
Anchorvssupplementary SOhasoneanchorskill(Java)andfoursupplementary
| blindness | skills. CandidateAhasonlyJava;CandidateBhasthe |     |     |     |     |           |     |
| --------- | ---------------------------------------------- | --- | --- | --- | --- | --------- | --- |
|           | foursupplementaryskillsbutnotJava.             |     |     |     |     | TMPranksB |     |
higher. Theengine’sclusterweightsrankAhigher.
Logisticalsignalsignored Two candidates with equal skill profiles, one in the
|     | SO city      | and one remote. |     | TMP   | ranks    | them | equal.    |
| --- | ------------ | --------------- | --- | ----- | -------- | ---- | --------- |
|     | The engine’s | compatibility   |     | model | surfaces |      | the local |
candidate.
| Consentignored | AstrongcandidatehasstatusNot |             |     |        | Interested.  |     | TMP  |
| -------------- | ---------------------------- | ----------- | --- | ------ | ------------ | --- | ---- |
|                | still ranks                  | them first. | The | engine | hard-filters |     | them |
beforescoring.
Senioritymismatch SO specifies SM grade; candidate is grade A.
|     | The engine’s | compatibility    |     | model | downweights |     | the |
| --- | ------------ | ---------------- | --- | ----- | ----------- | --- | --- |
|     | mismatch.    | TMPignoresgrade. |     |       |             |     |     |
Hireabilityprior Two candidates with identical skill profiles; one has
beensuccessfullyallocatedtothreesimilarroles,one
|     | is new | to the bench. | The | engine | surfaces | the | proven |
| --- | ------ | ------------- | --- | ------ | -------- | --- | ------ |
candidateviathehireabilityprior.
42

Tier1auto-correctssmalldeltas,Tier2appliesthecorrectionwithanotificationtothe
associate,andTier3holdstheprofileforHRreviewbeforeitisusedinaliveproposal.
7.10.4 ImplementationNotes
All scoring in the demo runs on the real trained artifacts: the 222 MB skill graph, the
globalRF,thecompatibilityLRmodel,andthe220-clusterKMeansandSVDpipeline.
Thesyntheticdataistheonlynon-realcomponent. ReasonstringsshownintheUIare
templatedanddeterministic,notgeneratedbyalanguagemodel,ensuringthedemois
fastandproducesconsistentoutputinalivesetting. AfakeTMPscorerimplementing
the{0,90,100}bucketingschemewithnocanonicalisationandnosubstitutioncreditis
includedspecificallytomaketheside-by-sidecomparisoninTab1meaningful.
43

CHAPTER 8
DISCUSSION AND FUTURE WORK
8.1 SUMMARYOFCONTRIBUTIONS
This project set out to address a concrete, measurable failure: Cognizant’s incumbent
staffingautomationrankedthewrongcandidateshigherthantherightones,withanAUC
of 0.335 on historical hiring data, and hiring managers were overriding it in 85% of
decisions. TheTalentIntelligenceEngineaddressesthisthroughathree-modulepipeline
groundedinhistoricalhiringoutcomesratherthansurfacekeywordoverlap.
A data-driven demand model. Module 1A replaces uniform keyword weighting with
per-cluster skill importance weights derived from a global Random Forest trained on
140,380historicalcandidateproposals,usingpermutationimportancerestrictedtoeach
of220clustervocabularies. The modelachievesacross-validatedAUCof0.6159and
improves Precision@3 on skill-based hiring decisions from 47.4% to 82.1% over the
TMPbaseline. ValidationagainstPM-assignedskilltagsconfirmsthemodelislearning
signalratherthannoise.
A large-scale Skill Graph. Module 1B encodes substitutability and prerequisite
relationships across 10,128 canonical technical skills, constructed via LLM-enriched
embeddings, large-scale LLM edge judgment across 18,499 batches, and a two-pass
direction correction procedure. The graph is consumed by the Matching Engine for
transfercreditscoringandbytheupskillingusecaseforidentifyingreachableskillgaps.
Asupplyintelligencelayer. Module2contributesahireabilityprior(globalRF,population
OOBAUC0.7073)capturingcandidatequalityindependentlyofanyspecificrole,andan
operational compatibility model(Logistic Regressionon ten candidate-SO pairfeatures)
capturinglogisticalfit. Athree-tierprofilecorrectionmechanismfordetectinginflated

or stale proficiency claims is specified and demonstrated on synthetic profiles, with
calibration to Cognizant’s internal project logs as the primary remaining deployment
step.
AnevaluatedMatchingEngine. Module3integratestheaboveintoasingleinterpretable
score function with five operational query modes and a normalised demand match
multipliedbytrainedsoft-adjustmentterms. Ablationresultsconfirmthateachcomponent
contributesmeaningfully,withtheskillgraphprovidingthelargestindividualgain(+0.090
AUC).Everyrankedresponseincludesafullscoredecompositiontosupportoperational
auditandmanagerfeedback.
8.2 LIMITATIONS
Rejectionreason quality. Theevaluationseparates skill-based fromlogisticalrejections,
butevenwithin theskill-basedsubset, rejectionreasons arePM-written freetext withno
standardisedtaxonomy. Tworejectionsexpressingthesameunderlyingskillmismatch
may be phrased entirely differently, making it impossible to aggregate them reliably
for model training or graph fine-tuning. A structured rejection taxonomy, where PMs
selectfromadefinedsetofskill-gapcategories,wouldsignificantlyimprovethesignal
qualityavailable tobothModule 1AandModule 1Bandis thesinglehighest-valuedata
improvementCognizantcouldmaketosupportthissystem.
Logisticalrejectionnoise. Fifty-sevenpercentofrejectionsarenon-skill-based,affecting
bothRFtrainingandgraphconstructionthroughout. Conservativesmoothinglimitsthe
distortion in both modules, but the noise cannot be eliminated without better rejection
taggingatsource.
Profilecorrectioncalibration. TheprojecthistorycorrectioninModule2isdemonstrated
onsyntheticprofiles. CalibrationtoCognizant’sinternalprojectlogs,whichwouldground
theLLM-basedproficiencyassessmentsinorganisation-specificworkdescriptions,was
46

outsidethescopeofthisprojectandistheprimaryremaininggaponthesupplyside.
End-to-end live evaluation. The full system has been evaluated on held-out historical
dataandcomparedagainsttheTMPbaseline. Anend-to-endliveevaluationdeploying
the engine alongside TMP and measuring actual hiring outcomes requires production
integrationandhasnotbeenconducted.
Fairnessanalysis. Thesystemlearnsfromhistoricalhiringdecisionswhichmayencode
past biases. No formal fairness audit has been conducted. Any deployment should be
precededbyanalysisacrossgrade,gender,tenure,andgeographydimensions.
8.3 FUTUREWORK
Structured rejection taxonomy. Introducing a standardised rejection reason taxonomy
intheSOworkflowwoulddirectlyimproveModule1A’strainingsignal,Module1B’s
graph fine-tuning, and the quality of the skill-based evaluation subset. This is the
highest-prioritydataimprovementandrequiresnomodellingchange.
Projectlogintegration. AccesstoCognizant’sinternalprojectworklogsatskilllevel
wouldallow Module2’sproject historycorrection tobecalibrated onreal internaldata,
replacingsyntheticdemonstrationwithempiricalgrounding. Themodule’sarchitecture
isdesignedtoaccommodatethisdirectly.
Skill Graph refinement from project outcomes. Module 1B’s edge weights currently
reflect LLM judgment with an empirical diagnostic but no modification. A stronger
signalwouldcomefromprojectperformancedata: ifemployeeswithskill 𝐴consistently
performwellonprojectsrequiringskill 𝐵,the 𝐴 → 𝐵 edgeshouldbestrengthened. This
requireslinkingassignmenthistorytoprojectoutcomerecords.
Global allocation layer. Use Cases 1 and 2 produce local match scores for individual
employee-SO pairs. A global allocation layer would select assignments maximising
47

aggregatematchqualityacrosssimultaneousSOssubjecttocapacityconstraints,bench
reduction objectives, and policy rules. The score function is designed to feed directly
intosuchanoptimisationlayer,whichisanaturalnextsteponcelocalmatchinghasbeen
validatedindeployment.
Fairnessconstraints. Ifapre-deploymentfairnessauditidentifiesdisparities,demographic
parityorequalisedoddsconstraintscanbeincorporatedintothecompatibilitylayer so
thatrankedoutputssatisfyadefinedfairnesscriterion.
Systemintegrationandretrainingcadence. DeploymentrequiresaliveSOfeed,aprofile
synchronisationmechanism,andaretrainingschedule. Aquarterlycadenceisreasonable
for the RF models given hiring data volume. The modular architecture allows each
componenttoberetrainedindependently.
Partialallocation. Thecurrentsystemtreatsavailabilityasbinary. Supportingfractional
allocationwouldsurfaceopportunitiesforpartiallyutilisedemployees,improvingbench
utilisationandopeningrolesthat arecurrentlyinvisibletobothemployeesandstaffing
managers.
48

BIBLIOGRAPHY
| 1.      |     |      | (2020). |     |     |     | Talent | marketplace |     | platforms |     |
| ------- | --- | ---- | ------- | --- | --- | --- | ------ | ----------- | --- | --------- | --- |
| Bersin, |     | J.   |         |     |     |     |        |             |     |           |     |
| explode |     | into | view.   |     |     |     |        |             |     |           |     |
https://joshbersin.com/2020/07/
talent-marketplace-platforms-explode-into-view/. JoshBersinCompany.
2. Business Insider (2025). How Salesforce is using AI career coaches
to hire employees internally. https://www.businessinsider.com/
salesforce-internal-ai-career-coaches-upskill-employees-2025-5.
| 3.    |       |       | (2024). | HRGraph: |     | Leveraging |     | LLMs | for HR data | knowledge |     |
| ----- | ----- | ----- | ------- | -------- | --- | ---------- | --- | ---- | ----------- | --------- | --- |
| Butt, | A. T. | W. et | al.     |          |     |            |     |      |             |           |     |
graphs with information propagation-based job recommendation.
|     |     |     |     |     |     |     |     |     | arXiv | preprint |     |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | ----- | -------- | --- |
arXiv:2408.13521.
4. C¸elik Ertug˘rul, D. and S. Bitirim (2025). Job recommender systems: A systematic
literaturereview, applications,open issues,andchallenges. JournalofBig Data,12(1),
140.
| 5.       | J.-J.,                |     |         | Poel,     | Develder, |     | and              | Demeester, | Large       | language |         |
| -------- | --------------------- | --- | ------- | --------- | --------- | --- | ---------------- | ---------- | ----------- | -------- | ------- |
| Decorte, |                       | J.  | Van Der |           | C.        |     |                  | T.         |             |          |         |
| models   | as batteries-included |     |         | zero-shot | ESCO      |     | skills matchers. |            |             |          |         |
|          |                       |     |         |           |           |     |                  | In         | Proceedings | of       | the 1st |
WorkshoponNaturalLanguageProcessingforHumanResources(NLP4HR).2023.
6. Gantcheva,I.,R.Jones,D.Kearns-Manolatos,J.Schwartz,L.Lee,andM.Rawat
(2020). Activating the internal talent marketplace. https://www2.deloitte.
com/us/en/insights/focus/technology-and-the-future-of-work/
| internal-talent-marketplace.html. |     |     |     |     |     | DeloitteInsights. |     |     |     |     |     |
| --------------------------------- | --- | --- | --- | --- | --- | ----------------- | --- | --- | --- | --- | --- |
7. T., Liu, and Terzi, Finding a team of experts in social networks.
| Lappas, |     | K.  |     | E.  |     |     |     |     |     |     | In  |
| ------- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
Proceedingsofthe15thACMSIGKDDInternationalConferenceonKnowledgeDiscovery
andDataMining.2009.
8. Mhamdi,D.,I.Ezzaouia,andK.Ghe´dira(2020). Jobrecommendationbasedonjob
profileclusteringandcandidateranking. Knowledge-BasedSystems,204,106214.
9. Mourtzis,D.,V.Siatras,I.Angelopoulos,andN.Panopoulos(2021). Anintelligent
model for workforce allocation taking into consideration the operator skills.
Procedia
CIRP,97,196–201.
10. Salam,M.A.,M.Aldawsari,andN.Nageh(2025). Bi-objectivejellyfishalgorithmfor
| teamformationproblem. |        |               |          | ScientificReports,15,32417. |         |     |       |            |              |     |     |
| --------------------- | ------ | ------------- | -------- | --------------------------- | ------- | --- | ----- | ---------- | ------------ | --- | --- |
| 11.                   |        |               |          |                             | (2023). |     | Using | artificial | intelligence |     | for |
| Smith                 | School | of            | Business |                             |         |     |       |            |              |     |     |
| internal              | talent | marketplaces. |          |                             |         |     |       |            |              |     |     |
https://smith.queensu.ca/insight/file/
Using-AI-for-Internal-Talent-Marketplaces.pdf. Smith Business Insights,
Queen’sUniversity.
49

| 12.     | E., Golin´ska-Dawson, | Bocewicz, | and         | (2024). Robust |
| ------- | --------------------- | --------- | ----------- | -------------- |
| Szwarc, | P.                    | G.        | Z. Banaszak |                |
scheduling of multi-skilled workforce allocation: Job rotation approach. Electronics,
13(2),392.
13. U.S. Department of Labor (). O*NET online: Occupational information network.
| https://www.onetonline.org. |     | Accessed2025. |     |     |
| --------------------------- | --- | ------------- | --- | --- |
14. Zhu, C., H. Zhu, H. Xiong, C. Ma, F. Xie, P. Ding, and P. Li (2018). Person-job
fit: Adapting the right talent for the right job with joint representation learning.
ACM
TransactionsonManagementInformationSystems,9(3),1–17.
50