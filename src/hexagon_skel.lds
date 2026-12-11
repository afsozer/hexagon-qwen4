PHDRS
{
  text PT_LOAD FILEHDR PHDRS FLAGS(5); /* R E */
  data PT_LOAD FLAGS(6); /* R W */
  dynamic PT_DYNAMIC FLAGS(6);
}

SECTIONS
{
  . = SIZEOF_HEADERS;
  .hash        : { *(.hash) } :text
  .dynsym      : { *(.dynsym) } :text
  .dynstr      : { *(.dynstr) } :text
  .rela.dyn    : { *(.rela.dyn) *(.rela.*) } :text
  .rela.plt    : { *(.rela.plt) } :text
  .plt         : { *(.plt) } :text
  .text        : ALIGN(16) { *(.text .text.*) } :text
  .rodata      : ALIGN(16) { *(.rodata .rodata.*) } :text

  . = ALIGN(0x1000);
  .dynamic     : { *(.dynamic) } :data :dynamic
  .got         : ALIGN(16) { *(.got .got.plt) } :data
  .data        : ALIGN(16) { *(.data .data.*) } :data
  .bss         : ALIGN(16) { *(.bss .bss.* COMMON) } :data

  /DISCARD/ : { *(.eh_frame) *(.comment) *(.note.GNU-stack) }
}
