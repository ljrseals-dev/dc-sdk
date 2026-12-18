#include "dc/ml/dcml12_sha256.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static uint8_t million_a[1000000];
static void check(const uint8_t*p,size_t n,const char*want){char got[65];dcml12_sha256_hex(p,n,got);assert(strcmp(got,want)==0);}
int main(void){
 static const uint8_t abc[]="abc";
 static const uint8_t boundary[]="abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
 memset(million_a,'a',sizeof(million_a));
 check(NULL,0,"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
 check(abc,3,"ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
 check(boundary,sizeof(boundary)-1,"248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
 check(million_a,sizeof(million_a),"cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
 puts("SHA-256 known vectors: PASS");return 0;
}
