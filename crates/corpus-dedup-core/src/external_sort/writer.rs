//! Buffered binary shard writer for fixed-width external-sort records.

use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::marker::PhantomData;
use std::path::Path;

use crate::error::Result;

use super::codec::FixedRecord;

/// Sequential buffered writer for fixed-width [`FixedRecord`] spill shard files.
pub struct SpillWriter<R: FixedRecord> {
    writer: BufWriter<File>,
    encode_buf: Vec<u8>,
    _marker: PhantomData<R>,
}

impl<R: FixedRecord> SpillWriter<R> {
    /// Creates or truncates a shard file at `path` for sequential writing.
    pub fn create(path: &Path) -> Result<Self> {
        let file = File::create(path)?;
        Ok(Self::from_file(file))
    }

    /// Opens (or creates) a shard file at `path` in append mode.
    pub fn append(path: &Path) -> Result<Self> {
        let file = OpenOptions::new().create(true).append(true).open(path)?;
        Ok(Self::from_file(file))
    }

    fn from_file(file: File) -> Self {
        Self {
            writer: BufWriter::new(file),
            encode_buf: vec![0_u8; R::BYTE_LEN],
            _marker: PhantomData,
        }
    }

    /// Encodes and writes a single record to the buffered shard.
    #[inline]
    pub fn write_record(&mut self, record: &R) -> Result<()> {
        record.encode(&mut self.encode_buf);
        self.writer.write_all(&self.encode_buf)?;
        Ok(())
    }

    /// Encodes and writes a contiguous slice of records to the buffered shard.
    pub fn write_slice(&mut self, records: &[R]) -> Result<()> {
        for record in records {
            self.write_record(record)?;
        }
        Ok(())
    }

    /// Flushes all buffered bytes to the underlying file and closes the writer.
    pub fn finish(mut self) -> Result<()> {
        self.writer.flush()?;
        Ok(())
    }
}
