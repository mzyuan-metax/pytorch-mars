SECTIONS
{
  OVERLAY :
  {
    .hc_fatbin { *(.hc_fatbin) }
  }
}
INSERT AFTER .comment;