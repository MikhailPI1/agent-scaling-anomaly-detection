%% mjest.cls -- LaTeX class for the Multidisciplinary Journal of Engineering,
%% Science and Technology (MJEST), NFC Institute of Engineering and Technology, Multan.
%% Version 1.0 (2026). Two-column A4 layout. Use with pdfLaTeX + BibTeX.
%% Wide figures and tables: use figure* / table* (they span both columns).
%%
%% Class options:
%%   review  -> double line spacing and line numbers (use for peer-review submissions)
%%   final   -> journal layout (default)
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{mjest_ru}[2026/11/28 v1.0 MJEST journal article class]

\newif\if@mjestreview \@mjestreviewfalse
\DeclareOption{review}{\@mjestreviewtrue}
\DeclareOption{final}{\@mjestreviewfalse}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[10pt,a4paper,twocolumn]{article}

%% ---------------------------------------------------------------- packages
\RequirePackage{amsmath,amssymb}
\RequirePackage{fontspec}
\setmainfont{Times New Roman}
\setsansfont{Arial}
\setmonofont{Consolas}
\RequirePackage[russian]{babel}
\RequirePackage[a4paper,top=22mm,bottom=22mm,left=17mm,right=17mm,headheight=14pt,headsep=7mm,columnsep=6mm]{geometry}
\RequirePackage[protrusion=true,expansion=false]{microtype}
\RequirePackage[dvipsnames,table]{xcolor}
\RequirePackage{graphicx}
\RequirePackage{booktabs,multirow,tabularx,array}
\RequirePackage{threeparttable}
\RequirePackage[labelfont={bf,color=mjestnavy},font=small,labelsep=period,skip=6pt]{caption}
\RequirePackage[labelformat=parens,labelfont=bf]{subcaption}
\RequirePackage{titlesec}
\RequirePackage{fancyhdr}
\RequirePackage{lastpage}
\RequirePackage{enumitem}
\RequirePackage[nocompress]{cite}
\RequirePackage{algorithm}
\RequirePackage{algpseudocode}
\RequirePackage{siunitx}
\RequirePackage{setspace}
\RequirePackage{lineno}
\RequirePackage{url}
\RequirePackage[colorlinks=true,linkcolor=mjestblue,citecolor=mjestblue,urlcolor=mjestteal,pdfborder={0 0 0}]{hyperref}

\definecolor{mjestnavy}{HTML}{0B2545}
\definecolor{mjestblue}{HTML}{2456C4}
\definecolor{mjestteal}{HTML}{0F9D8A}
\definecolor{mjestgold}{HTML}{D99A1E}
\definecolor{mjestgrey}{HTML}{5D6B7C}
\definecolor{mjestshade}{HTML}{F1F5FB}

\setlength{\parindent}{1em}
\setlength{\parskip}{0pt}
\setlist{itemsep=1pt,parsep=0pt,topsep=3pt,leftmargin=*}
%% compact reference list
\let\@mjestoldbib\thebibliography
\renewcommand{\thebibliography}[1]{\@mjestoldbib{#1}\footnotesize\setlength{\itemsep}{1pt}\setlength{\parsep}{0pt}}
\sisetup{detect-all, per-mode=symbol}
\urlstyle{same}
\if@mjestreview
  \doublespacing
  \linenumbers
\fi

%% ---------------------------------------------------------------- article metadata
\newcommand{\@journalname}{Междисциплинарный журнал инженерии, науки и технологий}
\newcommand{\@journalshort}{МЖИНТ}
\def\@volume{X}        \newcommand{\volume}[1]{\def\@volume{#1}}
\def\@issue{X}         \newcommand{\issue}[1]{\def\@issue{#1}}
\def\@pubyear{20XX}    \newcommand{\pubyear}[1]{\def\@pubyear{#1}}
\def\@pages{1--\pageref*{LastPage}} \newcommand{\pages}[1]{\def\@pages{#1}}
\def\@doi{10.XXXXX/mjest.XXXX.XXXX} \newcommand{\doi}[1]{\def\@doi{#1}}
\def\@issn{XXXX-XXXX}  \newcommand{\issn}[1]{\def\@issn{#1}}
\def\@articletype{Научная статья} \newcommand{\articletype}[1]{\def\@articletype{#1}}
\def\@manuscriptid{MJEST-20XX-XXXX} \newcommand{\manuscriptid}[1]{\def\@manuscriptid{#1}}
\def\@received{--} \newcommand{\received}[1]{\def\@received{#1}}
\def\@revised{--}  \newcommand{\revised}[1]{\def\@revised{#1}}
\def\@accepted{--} \newcommand{\accepted}[1]{\def\@accepted{#1}}
\def\@published{--} \newcommand{\published}[1]{\def\@published{#1}}
\def\@shorttitle{}   \newcommand{\shorttitle}[1]{\def\@shorttitle{#1}}
\def\@shortauthors{} \newcommand{\shortauthors}[1]{\def\@shortauthors{#1}}
\def\@corresponding{} \newcommand{\corresponding}[1]{\def\@corresponding{#1}}
\def\@keywords{}     \newcommand{\keywords}[1]{\def\@keywords{#1}}

%% ---------------------------------------------------------------- authors and affiliations
%% \addauthor[affiliation numbers]{Full Name}{ORCID or empty}
%% \addaffiliation{number}{Department, Institution, City, Country}
\newcommand{\orcidicon}{\textcolor{mjestteal}{\scriptsize\textsf{iD}}}
\def\@authorlist{}
\newcount\@authorcount \@authorcount=0
\newcommand{\addauthor}[3][]{%
  \global\advance\@authorcount by 1
  \ifnum\@authorcount>1 \g@addto@macro\@authorlist{, }\fi
  \g@addto@macro\@authorlist{#2\textsuperscript{#1}}%
  \if\relax\detokenize{#3}\relax\else
    \g@addto@macro\@authorlist{\,\href{https://orcid.org/#3}{\orcidicon}}%
  \fi}
\def\@affillist{}
\newcommand{\addaffiliation}[2]{%
  \g@addto@macro\@affillist{\par\noindent\textsuperscript{#1}\,#2}}

%% ---------------------------------------------------------------- abstract
\renewenvironment{abstract}{%
  \global\setbox\@abstractbox=\vbox\bgroup\hsize=\dimexpr\textwidth-8mm\relax\small\noindent}{\egroup}
\newsavebox{\@abstractbox}

%% ---------------------------------------------------------------- title block
\renewcommand{\maketitle}{\twocolumn[\@mjesttitleblock]\thispagestyle{mjestfirst}}
\newcommand{\@mjesttitleblock}{%
  \begingroup\singlespacing
  {\noindent\colorbox{mjestnavy}{\parbox{\dimexpr\textwidth-2\fboxsep}{\vspace{1.5mm}%
    {\color{white}\sffamily\bfseries\large \@journalshort\hfill\normalsize\@articletype}\\[1mm]
    {\color{white!80!mjestteal}\sffamily\footnotesize \@journalname\hfill ISSN \@issn}\vspace{1.5mm}}}}\par
  {\noindent\color{mjestteal}\rule{\textwidth}{1.2pt}}\par
  {\noindent\footnotesize\sffamily\color{mjestgrey}
    Том~\@volume, №~\@issue\ (\@pubyear), с.~\@pages\quad|\quad
    DOI: \href{https://doi.org/\@doi}{\@doi}\quad|\quad Номер рукописи: \@manuscriptid\par}
  \vspace{7mm}
  {\noindent\raggedright\fontsize{18}{22}\selectfont\bfseries\color{mjestnavy}\@title\par}
  \vspace{4mm}
  {\noindent\large\@authorlist\par}
  \vspace{2.5mm}
  {\footnotesize\color{black!80}\@affillist\par}
  \ifx\@corresponding\@empty\else
    {\footnotesize\par\noindent\textsuperscript{*}Автор для переписки: \@corresponding\par}%
  \fi
  \vspace{3mm}
  {\noindent\footnotesize\sffamily\color{mjestgrey}
    \textbf{Получено:} \@received\quad \textbf{Исправлено:} \@revised\quad
    \textbf{Принято:} \@accepted\quad \textbf{Опубликовано:} \@published\par}
  \vspace{4mm}
  \noindent\fcolorbox{mjestshade}{mjestshade}{\parbox{\dimexpr\textwidth-2\fboxsep-2\fboxrule}{%
    \vspace{2mm}\hspace*{2mm}{\sffamily\bfseries\color{mjestnavy}Аннотация}\par\vspace{1mm}
    \hspace*{2mm}\usebox{\@abstractbox}\par\vspace{2mm}
    \ifx\@keywords\@empty\else
      \hspace*{2mm}\parbox{\dimexpr\textwidth-8mm}{\small\textbf{\color{mjestnavy}Ключевые слова:} \@keywords}\par
    \fi\vspace{2mm}}}\par
  \vspace{2mm}
  {\noindent\scriptsize\color{mjestgrey}\copyright\ \@pubyear\ Автор(ы). Опубликовано NFC Institute of Engineering and Technology, Multan. Статья открытого доступа распространяется на условиях лицензии, указанной в политике журнала.\par}
  \endgroup
  \vspace{6mm}}

%% ---------------------------------------------------------------- headings
\titleformat{\section}{\large\bfseries\sffamily\color{mjestnavy}}{\thesection.}{0.5em}{}
\titleformat{\subsection}{\normalsize\bfseries\sffamily\color{mjestnavy}}{\thesubsection.}{0.5em}{}
\titleformat{\subsubsection}{\normalsize\itshape\bfseries}{\thesubsubsection.}{0.5em}{}
\titlespacing*{\section}{0pt}{14pt plus 2pt}{6pt}
\titlespacing*{\subsection}{0pt}{10pt plus 2pt}{4pt}
\titlespacing*{\subsubsection}{0pt}{8pt plus 2pt}{3pt}

%% ---------------------------------------------------------------- headers and footers
\fancypagestyle{mjestfirst}{%
  \fancyhf{}\renewcommand{\headrulewidth}{0pt}\renewcommand{\headrule}{}
  \fancyfoot[L]{\scriptsize\sffamily\color{mjestgrey}\@journalshort\ \@pubyear, \@volume(\@issue)}
  \fancyfoot[R]{\scriptsize\sffamily\color{mjestgrey}Стр. \thepage\ из \pageref*{LastPage}}}
\fancypagestyle{mjest}{%
  \fancyhf{}\renewcommand{\headrulewidth}{0.4pt}\renewcommand{\headrule}{\color{mjestteal}\hrule height 0.6pt}
  \fancyhead[L]{\scriptsize\sffamily\color{mjestgrey}\@shortauthors}
  \fancyhead[R]{\scriptsize\sffamily\color{mjestgrey}\@shorttitle}
  \fancyfoot[L]{\scriptsize\sffamily\color{mjestgrey}\@journalshort\ \@pubyear, \@volume(\@issue) \textbar\ DOI: \@doi}
  \fancyfoot[R]{\scriptsize\sffamily\color{mjestgrey}Стр. \thepage\ из \pageref*{LastPage}}}
\pagestyle{mjest}

%% ---------------------------------------------------------------- declarations (back matter)
%% \statement{Heading}{Text}  e.g. \statement{Funding}{This work received no external funding.}
\newcommand{\backmatter}{\par\vspace{4mm}{\noindent\color{mjestteal}\rule{\columnwidth}{0.6pt}}\par\vspace{1mm}}
\newcommand{\statement}[2]{\par\vspace{1.5mm}\noindent{\sffamily\bfseries\small\color{mjestnavy}#1.}\ {\small#2}\par}

%% ---------------------------------------------------------------- nomenclature
\newenvironment{nomenclature}{%
  \section*{Обозначения}\footnotesize\noindent\tabularx{\columnwidth}{@{}l X@{}}}{\endtabularx}

%% ---------------------------------------------------------------- author biographies
%% \begin{biography}{photo-file}{Name}  text  \end{biography}
\newenvironment{biography}[2]{%
  \par\vspace{3mm}\noindent
  \begin{minipage}[t]{23mm}\vspace{0pt}\includegraphics[width=23mm,height=29mm,keepaspectratio]{#1}\end{minipage}\hfill
  \begin{minipage}[t]{\dimexpr\columnwidth-27mm}\vspace{0pt}\small\textbf{\color{mjestnavy}#2}\ }{\end{minipage}\par\vspace{2mm}}

%% ---------------------------------------------------------------- appendix numbering
\g@addto@macro\appendix{%
  \@addtoreset{equation}{section}\@addtoreset{figure}{section}\@addtoreset{table}{section}%
  \renewcommand{\thesection}{\Alph{section}}%
  \renewcommand{\theequation}{\thesection.\arabic{equation}}%
  \renewcommand{\thefigure}{\thesection.\arabic{figure}}%
  \renewcommand{\thetable}{\thesection.\arabic{table}}%
  \titleformat{\section}{\large\bfseries\sffamily\color{mjestnavy}}{Приложение \thesection.}{0.5em}{}}

\endinput
