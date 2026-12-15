args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(kaos))
stopifnot(as.character(packageVersion('kaos')) == '0.1.2')
seqs <- readLines(args[1], warn=FALSE)
out <- file(args[2], 'wb')
for (s in seqs) {
  g <- cgr(strsplit(s, '')[[1]], seq.base='AMINO', res=64)
  v0 <- vectorize(g)
  v <- if (is.character(v0)) as.double(strsplit(trimws(paste(v0, collapse=" ")), "[[:space:]]+")[[1]]) else as.double(v0)
  stopifnot(identical(sort(v), sort(as.double(g$matrix))))
  stopifnot(length(v)==4096, all(is.finite(v)), all(v>=0), sum(v)==nchar(s))
  writeBin(v, out, size=8, endian='little')
}
close(out)
