# Ajuste do Estudo 37 (diario, Entrada 191): uma corrida do irace para uma familia e um ajuste k. Uso: Rscript irace_etapa37.R FAMILIA K DIR CONJUNTO [ORCAMENTO NIVEL]
# RETOMAVEL: cada execucao do ALNS e gravada em DIR/exec_<familia>_<k>.csv antes de o irace ve-la; uma nova chamada repete a corrida do irace com a mesma semente e le do CSV o que ja existe.
.libPaths(path.expand("~/Rlibs")); suppressPackageStartupMessages(library(irace))
a <- commandArgs(TRUE); fam <- a[1]; k <- as.integer(a[2]); dir <- a[3]; conj <- a[4]
orc <- if (length(a) > 4) as.integer(a[5]) else c(Uq = 300L, RPt = 600L, S = 2400L)[[fam]]
nivel <- if (length(a) > 5) a[6] else "1"
semente <- 370000L + 100L * match(fam, c("Uq", "RPt", "S")) + k
dir.create(dir, showWarnings = FALSE, recursive = TRUE)
dir <- normalizePath(dir)                               # o irace resolve caminhos relativos a partir de execDir
arq <- file.path(dir, sprintf("exec_%s_%d.csv", fam, k))

KD <- 12L; KR <- 9L
ops <- c(paste0("d", 1:KD), paste0("r", 1:KR))
linhas <- 'q "" r (0.1, 1.5)'                         # espaco de parametros no formato de texto do irace
ini <- data.frame(q = 1)                                # configuracao inicial: os valores padrao (selecao uniforme, ou RP sem ajuste)
if (fam == "RPt") {
  linhas <- c(linhas, 'rho "" r,log (0.01, 0.9)', 'segmento "" i,log (10, 1000)')
  ini <- data.frame(q = 1, rho = 0.1, segmento = 100L)
} else if (fam == "S") {
  for (o in ops) {
    linhas <- c(linhas, sprintf('i%s "" c (0, 1)', o), sprintf('w%s "" r,log (0.1, 10) | i%s == "1"', o, o))
    ini[[paste0("i", o)]] <- "1"; ini[[paste0("w", o)]] <- 1
  }
  nenhum <- function(p, n) paste(sprintf('(i%s%d == "0")', p, 1:n), collapse = " & ")
  linhas <- c(linhas, "[forbidden]", nenhum("d", KD), nenhum("r", KR))
}
par <- readParameters(text = linhas)
texto <- function(cfg) {
  v <- sapply(par$names, function(n) { x <- cfg[[n]]; if (is.na(x)) "0" else if (is.character(x)) x else format(x, digits = 15, scientific = FALSE, trim = TRUE) })
  paste(par$names, v, sep = "=", collapse = ";")
}
cache <- new.env(hash = TRUE)
if (file.exists(arq) && file.size(arq) > 0) {
  d <- read.csv(arq, colClasses = "character")
  for (i in seq_len(nrow(d))) assign(paste(d$config[i], d$instancia[i], d$seed[i], sep = "\t"), as.numeric(d$gap_pct[i]), envir = cache)
  cat(sprintf("retomando: %d execucoes em cache\n", nrow(d)))
}
# servidor Python: duas filas nomeadas (entrada e saida)
fi <- tempfile("ent37"); fo <- tempfile("sai37"); system2("mkfifo", c(fi, fo))
system(sprintf("python3 -u estudo_aos/run_aos_etapa37.py --servir %s %s %s --nivel %s < %s > %s &", fam, conj, arq, nivel, fi, fo))
ent <- fifo(fi, "w", blocking = TRUE); sai <- fifo(fo, "r", blocking = TRUE)
novas <- 0L
executar <- function(experiment, scenario) {
  key <- paste(texto(experiment$configuration), experiment$instance, as.character(experiment$seed), sep = "\t")
  g <- cache[[key]]
  if (is.null(g)) {
    writeLines(key, ent); flush(ent)
    r <- readLines(sai, 1L)
    if (length(r) != 1L || !startsWith(r, "GAP ")) stop("servidor Python falhou: ", paste(r, collapse = " "))
    g <- as.numeric(substring(r, 5)); assign(key, g, envir = cache); novas <<- novas + 1L
  }
  list(cost = g)
}
insts <- sort(sub("\\.vrp$", "", list.files(file.path("instances", conj), pattern = "\\.vrp$")))
arq_ini <- tempfile("ini37"); write.table(ini, arq_ini, row.names = FALSE, quote = TRUE)
cen <- list(targetRunner = executar, instances = insts, maxExperiments = orc, seed = semente, configurationsFile = arq_ini,
            logFile = file.path(dir, sprintf("irace_%s_%d.Rdata", fam, k)), parallel = 1, execDir = tempdir())     # o resto e o padrao do irace 4.5.1 (elitista, teste de Friedman)
cen$parameters <- par
res <- irace(scenario = cen)
melhor <- texto(as.list(res[1, par$names, drop = FALSE]))
writeLines(melhor, file.path(dir, sprintf("final_%s_%d.txt", fam, k)))
write.csv(res, file.path(dir, sprintf("elites_%s_%d.csv", fam, k)), row.names = FALSE)
close(ent); close(sai); unlink(c(fi, fo))
cat(sprintf("AJUSTE %s %d CONCLUIDO: %d execucoes novas; melhor: %s\n", fam, k, novas, melhor))
